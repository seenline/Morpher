"""Local Linux measurement of PostgreSQL backends and MySQL connections.

Every candidate gets a fresh connection, fixed settings and a full
rollback warmup. Only samples between BEGIN and ROLLBACK confirmation count.
"""
import gzip
import json
import os
import subprocess
import sys
import time
from contextlib import closing, contextmanager, nullcontext
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit
from select import select

import psycopg

from Generation.tools import _sampler as _resource_sampler
from Generation.workflow.resource_policy import Resource
from Generation.tools.execute_transaction import replay_transaction, in_transaction

PROC=Path('/proc')


def _open_lock(path):
    try:
        return os.open(path, os.O_RDONLY)
    except FileNotFoundError:
        pass
    try:
        return os.open(path, os.O_RDONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        return os.open(path, os.O_RDONLY)

POSTGRES_SETTINGS = {
    'max_parallel_workers_per_gather': '0', 'jit': 'off',
    'cursor_tuple_fraction': '1.0', 'lock_timeout': '2000ms',
}


class ServerPool:
    def __init__(self, root, benchmark, policy, budget, output, *, backend='postgres', session_memory=False):
        self.instances, self.benchmark = root, benchmark
        self.backend = backend
        if session_memory and backend != 'mysql':
            raise ValueError('Connection TOTAL_MEMORY measurement requires MySQL')
        self.session_memory = session_memory
        self.policy, self.budget, self.output = policy, budget, Path(output)
        root.require_local()
        self.dsns = root.dsns
        if max(policy.search_instance, *policy.confirmation_instances) > len(self.dsns):
            raise ValueError('The policy selects an instance missing from the configured pool')
        self.containers = {}
        snapshot_file = root.inspect_file
        snapshot = json.loads(Path(snapshot_file).read_bytes()) if snapshot_file else None
        for index, name in enumerate(root.containers, 1):
            self.containers[index] = None
            if not name:
                continue
            if snapshot is None:
                inspected = subprocess.run(['docker', 'inspect', '--type', 'container', '--', name],
                                           check=True, capture_output=True, text=True)
                data = json.loads(inspected.stdout)[0]
            else:
                data = next((item for item in snapshot if item['Name'].lstrip('/') == name), None)
                if data is None:
                    raise ValueError('Container missing from inspect snapshot: ' + name)
            if not data['State']['Running'] or not data['State']['Pid']:
                raise RuntimeError('Database container is stopped: ' + name)
            if snapshot is not None and data['Id'] not in (PROC / str(data['State']['Pid']) / 'cgroup').read_text():
                raise RuntimeError('Stale inspect snapshot; refresh it after a container restart')
            verify_hostname = backend == 'mysql' and 'NetworkSettings' not in data
            if not verify_hostname:
                port = urlsplit(self.dsns[index-1]).port or (5432 if backend == 'postgres' else 3306)
                published = data['NetworkSettings']['Ports'].values()
                if not any(int(binding['HostPort']) == port for bindings in published for binding in bindings or []):
                    raise ValueError('The DSN port is not published by the configured database container')
            self.containers[index] = {'host_pid': data['State']['Pid'], 'container_id': data['Id'], 'verify_hostname': verify_hostname}
        self.sequence=0
        self._exclusive_depth=0
        (self.output/'samples').mkdir(parents=True,exist_ok=True)

    @contextmanager
    def exclusive(self):
        import fcntl
        if self._exclusive_depth:
            self._exclusive_depth+=1
            try:
                yield
            finally:
                self._exclusive_depth-=1
            return
        with os.fdopen(_open_lock(self.instances.lock)) as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            self._exclusive_depth=1
            try:
                yield
            finally:
                self._exclusive_depth=0

    def connect(self, instance):
        if self.backend == 'mysql':
            from Generation.tools.mysql_sampling import ResourceMySQLConnection
            return ResourceMySQLConnection(self.dsns[instance-1], self.policy.statement_timeout_sec)
        return psycopg.connect(self.dsns[instance-1],autocommit=True,connect_timeout=10)

    def configure(self,conn,instance):
        if self.backend == 'mysql':
            from Generation.tools.mysql_sampling import configure_mysql
            container = self.containers[instance]
            if container and container['verify_hostname']:
                with conn.execute('SELECT @@hostname') as cursor:
                    host, = cursor.fetchone()
                if len(host) < 12 or not container['container_id'].startswith(host):
                    raise ValueError('Provide a full inspect snapshot with published ports for a custom MySQL hostname')
            return configure_mysql(conn, self.instances.observer, self.policy.statement_timeout_sec)
        pid,identity=conn.execute("SELECT pg_backend_pid(), concat(current_database(), '@', inet_server_addr(), ':', inet_server_port())").fetchone()
        for name,value in {**POSTGRES_SETTINGS,'statement_timeout':str(self.policy.statement_timeout_sec)+'s'}.items():
            conn.execute('SELECT set_config(%s,%s,false)',(name,value)).close()
        other=conn.execute("SELECT count(*) FROM pg_stat_activity WHERE backend_type='client backend' AND pid<>pg_backend_pid()").fetchone()[0]
        if other:
            raise RuntimeError(f'Independent measurement requires no other SQL clients, found {other}')
        settings=dict(conn.execute("SELECT name,setting FROM pg_settings WHERE name IN ('work_mem','shared_buffers','jit','max_parallel_workers_per_gather','cursor_tuple_fraction')").fetchall())
        return pid,identity,settings

    def measure(self,tx,instance=1,*,final=False):
        with self.exclusive():
            return self._measure(tx,instance,final=final)

    def _measure(self,tx,instance=1,*,final=False):
        self.sequence+=1
        raw_path=self.output/'samples'/f'{self.sequence:04d}-instance-{instance}.json.gz'
        statements=[s.sql for s in tx.statements]
        executable = self.physical_statements(statements)
        kinds=[s.kind for s in tx.statements]
        attempts=0
        def replay(conn,cpu=None):
            nonlocal attempts
            self.budget.spend(Resource.DB_EXECUTIONS,purpose='final_resource_replay' if final else 'resource_probe',final=final)
            attempts+=1
            return replay_transaction(conn,self.backend,executable,kinds,cpu,self.policy.statement_timeout_sec)
        with closing(self.connect(instance)) as conn:
            pid,identity,settings=self.configure(conn,instance)
            task,rss=local_task(self.backend,pid,self.containers[instance])
            cpu,source,start=cpu_counter(task)
            with memory_sampler(rss,self.policy.sample_interval_ms) as (sample,rss_start):
                warmup=replay(conn)
                connection_sampler = nullcontext()
                if self.session_memory:
                    from Generation.tools.mysql_sampling import (
                        session_memory_sampler,
                        summarize_session_memory,
                    )
                    connection_sampler = session_memory_sampler(conn, self.instances.observer)
                with connection_sampler as connection_memory:
                    sample({'command':'start'},'started')
                    time.sleep(.10)
                    idle=sample({'command':'stop'},'stopped')['samples']
                    sample({'command':'start'},'started')
                    replays=[];wall_ns=0
                    minimum=self.policy.confirmation_replays if final else self.policy.min_replays
                    try:
                        while len(replays)<minimum or (wall_ns<self.policy.min_measured_sec*1e9 and len(replays)<self.policy.max_replays):
                            record=replay(conn,cpu)
                            replays.append(record)
                            wall_ns+=record['end_ns']-record['begin_ns']
                    finally:
                        block=sample({'command':'stop'},'stopped')
                if in_transaction(conn, self.backend):
                    raise RuntimeError('Connection did not return to idle after rollback')
        samples=active_samples(block['samples'],replays)
        if len(samples)<2 or not wall_ns:
            raise RuntimeError('Insufficient actual transaction sampling evidence')
        cpu_ns=sum(r['cpu_ns'] for r in replays)
        read_ns=sum(sum(d for d,k in zip(r['statement_wall_ns'],kinds) if k=='SELECT') for r in replays)
        write_ns=sum(sum(d for d,k in zip(r['statement_wall_ns'],kinds) if k=='UPDATE') for r in replays)
        memory_sum=sum(kib for _,kib in samples)
        raw={'sql':statements,'kinds':kinds,'warmup':warmup,'idle_samples':idle,
             'window_samples':block['samples'],'replays':replays,'settings':settings,
             'instance':instance,'backend_host_pid':int(task.name),'backend_start_ticks':start,
             'instance_identity':identity}
        if self.backend == 'mysql':
            raw.update(executed_sql=executable, cpu_scope='connection_thread',
                       rss_scope='mysqld_process', rss_process_host_pid=int(rss.name),
                       rss_process_start_ticks=rss_start)
        connection_summary = {}
        if connection_memory is not None:
            raw['session_memory'] = connection_memory
        with gzip.open(raw_path,'wt',encoding='utf-8',compresslevel=3) as f:
            json.dump(raw,f,separators=(',',':'))
        if connection_memory is not None:
            connection_summary, replay_memory = summarize_session_memory(connection_memory, replays)
        per_replay=[]
        for r in replays:
            active=active_samples(block['samples'],[r])
            rn=sum(d for d,k in zip(r['statement_wall_ns'],kinds) if k=='SELECT')
            wn=sum(d for d,k in zip(r['statement_wall_ns'],kinds) if k=='UPDATE')
            per_replay.append({'cpu_utilization_percent_one_core':100*r['cpu_ns']/(r['end_ns']-r['begin_ns']),
                'rss_anon_mean_mib':sum(v for _,v in active)/len(active)/1024 if active else None,
                'read_time_ratio':rn/(rn+wn),'latency_sec':(r['statements_end_ns']-r['begin_ns'])/1e9,
                'rollback':True,'effective_work':True,'sample_count':len(active)})
        if connection_memory is not None:
            for detail, value in zip(per_replay, replay_memory):
                detail['session_memory_mean_mib'] = value
        return {**connection_summary, 'cpu_utilization_percent_one_core':100*cpu_ns/wall_ns,
                'rss_anon_mean_mib':memory_sum/len(samples)/1024,
                'rss_anon_peak_mib':max(k for _,k in samples)/1024,
                'read_time_ratio':read_ns/(read_ns+write_ns),
                'latency_sec':sum(r['statements_end_ns']-r['begin_ns'] for r in replays)/len(replays)/1e9,
                'transaction_wall_sec':wall_ns/len(replays)/1e9,'read_sec':read_ns/len(replays)/1e9,
                'write_sec':write_ns/len(replays)/1e9,'cpu_ns':cpu_ns,'wall_ns':wall_ns,
                'rss_anon_sample_count':len(samples),'rss_anon_sum_kib':memory_sum,
                'replays':per_replay,'rollback':True,'effective_work':True,
                'rollback_executions':attempts,'instance':instance,'instance_identity':identity,
                'backend_host_pid':int(task.name),'backend_start_ticks':start,'cpu_source':source,
                'settings':settings,'statement_rows':replays[0]['statement_rows'],
                'idle_rss_anon_mib':sum(v for _,v in idle)/len(idle)/1024,
                'raw_samples_file':str(raw_path.relative_to(self.output)),
                'raw_samples_sha256':sha256(raw_path.read_bytes()).hexdigest()}

    def physical_statements(self, statements):
        if self.backend == 'mysql':
            from Generation.tools.mysql_sampling import translate_mysql
            return [translate_mysql(statement) for statement in statements]
        return statements

    def mysql_resident_mib(self, instance, thread_id):
        _, process = local_task('mysql', thread_id, self.containers[instance])
        return int(proc_status(process)['RssAnon'].split()[0]) / 1024


def proc_status(directory):
    return dict(line.split(":", 1) for line in (directory / "status").read_text().splitlines() if ":" in line)


def local_task(backend, namespaced_id, container):
    if container is None:
        task = PROC / str(namespaced_id)
        status = proc_status(task)
        process = PROC / status['Tgid'].strip()
        expected = ('postgres', 'postmaster') if backend == 'postgres' else ('mysqld',)
        if proc_status(process)['Name'].strip() not in expected:
            raise RuntimeError('Database task is outside the local PID namespace; configure MORPHER_DB_CONTAINER')
        return task, process

    init = PROC / str(container['host_pid'])
    def same_container(process):
        try:
            return (process/'ns/pid').stat().st_ino == (init/'ns/pid').stat().st_ino
        except PermissionError:
            return container['container_id'] in (process/'cgroup').read_text()

    for process in PROC.iterdir():
        if not process.name.isdigit():
            continue
        try:
            status = proc_status(process)
            names = ('postgres', 'postmaster') if backend == 'postgres' else ('mysqld',)
            if status['Name'].strip() not in names or not same_container(process):
                continue
            if backend == 'postgres':
                if int(status['NSpid'].split()[-1]) == namespaced_id:
                    return process, process
            else:
                for task in (process/'task').iterdir():
                    if int(proc_status(task)['NSpid'].split()[-1]) == namespaced_id:
                        return task, process
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    raise RuntimeError(f"No local database task matches the container PID/TID {namespaced_id}")


def cpu_counter(task):
    identity, _ = _resource_sampler.process_stat(task)
    schedstat = task / "schedstat"
    source = "schedstat"
    try:
        int(schedstat.read_text().split()[0])
    except OSError:
        source = "stat_utime_plus_stime"
    ticks_per_sec = os.sysconf("SC_CLK_TCK")

    def read():
        start, ticks = _resource_sampler.process_stat(task)
        if start != identity:
            raise RuntimeError("Connection task identity changed")
        if source == "schedstat":
            return int(schedstat.read_text().split()[0])
        return round(ticks * 1e9 / ticks_per_sec)

    return read, source, identity


@contextmanager
def memory_sampler(rss_process, interval_ms=1.):
    with subprocess.Popen([sys.executable, "-I", "-B", "-u", _resource_sampler.__file__],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1) as process:
        def exchange(payload, event):
            print(json.dumps(payload), file=process.stdin, flush=True)
            if not select([process.stdout], [], [], 30)[0]:
                raise TimeoutError("Memory sampler did not respond")
            line = process.stdout.readline()
            if not line:
                raise RuntimeError("Memory sampler exited before delivering samples")
            response = json.loads(line)
            if response["event"] != event:
                raise RuntimeError(f"Unexpected sampler event {response['event']}")
            return response

        try:
            ready = exchange({"pid": int(rss_process.name), "interval_ms": interval_ms}, "ready")
            yield exchange, ready["start_ticks"]
        finally:
            if process.poll() is None:
                try:
                    print('{"command":"quit"}', file=process.stdin, flush=True)
                    process.wait(timeout=5)
                except (OSError, subprocess.TimeoutExpired):
                    process.kill()
                    process.wait()


def active_samples(samples, replays):
    active = []
    index = 0
    for stamp, kib in samples:
        while index < len(replays) and stamp > replays[index]["end_ns"]:
            index += 1
        if index == len(replays):
            break
        if replays[index]["begin_ns"] <= stamp:
            active.append([stamp, kib])
    return active
