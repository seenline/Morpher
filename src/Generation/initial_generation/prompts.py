"""Business and range-control prompts for CPU and memory targets."""

from Generation.initial_generation.candidate import _schema_context
from Generation.tools.config import skill_text


COLUMN_SEMANTICS = skill_text('shared/chbenchmark', 'column_semantics')


GENERATION = (
    skill_text('generation/resources', 'postgres_header')
    + skill_text('generation/resources', 'common') + COLUMN_SEMANTICS
)


def generation_prompt(benchmark, backend, metric=None):
    if backend == 'mysql':
        profile = 'mysql_session' if metric == 'session_memory' else 'mysql'
        prompt = (skill_text('generation/resources', profile + '_header')
                  + skill_text('generation/resources', 'common'))
        if benchmark == 'chbenchmark':
            prompt += COLUMN_SEMANTICS
        return prompt + skill_text('generation/resources', profile + '_sql')
    return GENERATION if benchmark == 'chbenchmark' else GENERATION.removesuffix(COLUMN_SEMANTICS)


def generation_context(schema, history, objective, seed, feedback=None, *, backend='postgres'):
    numeric=[]
    for row in history:
        rm=row.get("execution_profile",{}).get("resource_measurement",{})
        timing={k:v for k,v in rm.get('replay_timing',{}).items()
                if k in ('latency_mean_sec_excluding_rollback','read_time_ratio',
                         'read_time_total_ns','write_time_total_ns')
                and type(v) in (int,float)}
        paired=all(k in timing for k in ('latency_mean_sec_excluding_rollback','read_time_ratio'))
        summary={k:rm.get(k) for k in ('cpu_utilization_percent_one_core','rss_anon_mean_mib',
                 'rss_anon_peak_mib','rollback_executions') if type(rm.get(k)) in (int,float)}
        if objective.metric == 'session_memory':
            summary.pop('rss_anon_mean_mib', None)
            summary.pop('rss_anon_peak_mib', None)
        summary['replay_timing']=timing
        summary['measured_statement_rows']=[t['statement_rows'] for t in rm.get('trials',[])
            if isinstance(t.get('statement_rows'),list)
            and all(type(v) is int and v>=0 for v in t['statement_rows'])]
        numeric.append({"latency_sec":timing['latency_mean_sec_excluding_rollback'] if paired else row.get("latency_sec"),
                        "read_time_ratio":timing['read_time_ratio'] if paired else row.get("read_time_ratio"),
                        "timing_source":"same_resource_replays" if paired else "separate_legacy_history_timing",
                        "statement_counts":{k:v for k,v in row.get('statement_counts',{}).items()
                            if k in ('SELECT','UPDATE') and type(v) is int and v>=0},
                        "resource_summary":summary, "dataset_row_counts":row.get("dataset_row_counts",{})})
    guidance=[]
    if objective.metric == 'cpu' and objective.value <= 75:
        guidance.append(skill_text('generation/objectives', 'cpu_low'))
    if objective.metric == 'cpu' and objective.value >= 90:
        guidance.append(skill_text('generation/objectives', 'cpu_high'))
    if objective.metric == 'memory' and objective.value <= 4:
        guidance.append(skill_text('generation/objectives', 'memory_low'))
    if objective.metric == 'memory' and objective.value >= 20 and backend == 'postgres':
        guidance.append(skill_text('generation/objectives', 'memory_high'))
    if objective.metric == 'session_memory':
        guidance.append(
            skill_text('generation/objectives', 'mysql_session_memory')
        )
    elif backend == 'mysql':
        guidance.append(skill_text('generation/objectives', 'mysql_process_memory'))
    return {"objective":objective.describe(),"schema":_schema_context(schema),
            "live_data_context":schema.data_profile.get('resource_design_context',{}),
            "resource_design_guidance":guidance,
            "estimated_rows":schema.data_profile.get("estimated_table_rows",{}),
            "numeric_history_reference":numeric,"seed":seed,"task_feedback":feedback}
