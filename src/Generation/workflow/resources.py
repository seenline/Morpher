"""Generate resource-targeted transactions, tune their ranges, replan and confirm."""
from Generation.structural_replanning.resources import redesign_feedback, freeze_contract, inherit_contract_descriptions
import json
import time
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import psycopg
from psycopg import sql

from Generation.tools.config import benchmark_resources, skill_text
from Generation.tools.database import DatabaseSettings, load_postgres_profile
from Generation.tools.json_io import save
from Generation.range_tuning.ranges import propagate_authorized_ranges, validate_outer_scopes
from Generation.inputs.schema import load_schema
from Generation.semantic_review.lineage import complete_declared_keys
from Generation.semantic_review.sql import semantic_rejection

from Generation.selection.resources import evaluate_confirmation
from Generation import ENGINE_NAME
from Generation.workflow.resource_policy import BudgetExhausted, Resource, WorkBudget
from Generation.range_tuning.resource_response import current_response_window, pool_repeated_observations, suggestion
from Generation.inputs.statistics import load_mysql_data_context, load_resource_data_context
from Generation.tools.resource_llm import JsonModel, ModelRequestError
from Generation.tools.resource_sampling import ServerPool
from Generation.initial_generation.prompts import generation_context, generation_prompt
from Generation.semantic_review.prompt import review_prompt
from Generation.range_tuning.resource_bounds import apply_widths, bind_axes, complete_linked_ranges
from Generation.initial_generation.resource_proposal import (
    ResourceProposal,
    distinct_physical_aliases,
    hydrate,
)
from Generation.semantic_review.resource_score import (
    ResourceReview,
    authorized_ranges,
    reference_rows,
    score,
    structure_key,
)


class ResourceMorpher:
    method='morpher'

    def __init__(self, model, policy, objective, instances, benchmark, output, seed=42000, *,
                 backend='postgres'):
        self.policy,self.objective,self.seed=policy,objective,seed
        self.backend,self.benchmark=backend,benchmark
        self.output=Path(output).resolve()
        if (self.output/'result.json').exists():
            raise ValueError('Use a fresh run directory; existing results are immutable')
        self.output.mkdir(parents=True,exist_ok=True)
        self.budget=WorkBudget(policy.budget_policy())
        self.model=JsonModel(replace(model,generation_reasoning_effort='disabled',timeout_sec=210),self.budget)
        self.model.on_event=lambda e:self.event('model_request',**e)
        self.model.on_exchange=self.exchange
        self.started=time.monotonic()
        self.archive=[];self.families=[];self.confirmations=[];self.errors=[];self.confirmed_keys=set()
        self.last_raw_proposal=None
        self.pool=ServerPool(instances,benchmark,policy,self.budget,self.output,backend=backend,
                             session_memory=objective.metric=='session_memory')
        resources=benchmark_resources(benchmark)
        self.schema=load_schema(resources/'schema.sql')
        history_path=instances.history
        self.history=json.loads(history_path.read_bytes())
        self.references=reference_rows(self.history,resources/'novelty_ranges.json')
        self.known={r['structure'] for r in self.references}
        self.exact_known={structure_key(r['sql'],[]) for r in self.references}
        settings=DatabaseSettings(database_schema=benchmark,sandbox_dsn=self.pool.dsns[0],
            database_pool_dsns=';'.join(self.pool.dsns))
        with self.pool.exclusive():
            if backend == 'mysql':
                self.schema.data_profile = {
                    'backend': backend, 'columns': {},
                    'estimated_table_rows': {},
                }
            else:
                self.schema.data_profile=load_postgres_profile(settings,self.schema)
            with closing(self.pool.connect(1)) as conn:
                task_id, _, session_settings = self.pool.configure(conn,1)
                if backend == 'mysql':
                    with conn.execute('SELECT TABLE_NAME, TABLE_ROWS FROM information_schema.TABLES WHERE TABLE_SCHEMA=%s', (benchmark,)) as cursor:
                        estimates = {name: int(count or 0) for name, count in cursor.fetchall()}
                    self.schema.data_profile['estimated_table_rows'] = estimates
                    context = load_mysql_data_context(conn, self.schema)
                    context['configured_session_settings'] = session_settings
                    if objective.metric=='session_memory':
                        from Generation.tools.mysql_sampling import session_memory_sampler
                        with session_memory_sampler(conn, instances.observer) as sampler:
                            context['session_memory_instruments_enabled'] = sampler['enabled_memory_instruments']
                    else:
                        context['process_idle_rss_anon_mib'] = self.pool.mysql_resident_mib(1, task_id)
                else:
                    context = load_resource_data_context(conn,self.schema)
                self.schema.data_profile['resource_design_context']=context
        self.event('prepared',objective=objective.describe(),history_reference_count=len(self.references))

    def event(self,stage,**data):
        event={'stage':stage,'elapsed_sec':round(time.monotonic()-self.started,3),**data}
        with (self.output/'trace.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(event,ensure_ascii=False,default=str,allow_nan=False)+'\n')
        brief={k:event[k] for k in ('stage','elapsed_sec','family','http_status','purpose','error','widths','metric_value','read_time_ratio','reason') if k in event}
        print(json.dumps(brief,ensure_ascii=False),flush=True)

    def exchange(self,value):
        if value.get('purpose')=='fresh_generation':
            try:
                self.last_raw_proposal=json.loads(value['response']['choices'][0]['message']['content'])
            except (TypeError,KeyError,IndexError,ValueError):
                self.last_raw_proposal=None

    def domains(self,case):
        metadata={f'{c.table}.{c.name}':c for c in self.schema.columns}
        keys=sorted({r['column'] for r in case.scope_plan if r['adjustable']})
        domains={}
        with self.pool.exclusive(), closing(self.pool.connect(1)) as conn:
            if self.backend == 'mysql':
                from Generation.tools.database import identifier
                conn.execute('SET SESSION max_execution_time=15000').close()
            else:
                conn.execute("SET statement_timeout = '15000ms'").close()
            for key in keys:
                c=metadata[key]
                if self.backend == 'mysql':
                    column = identifier(c.name, backend='mysql')
                    table = identifier(self.schema.schema_name,c.table,backend='mysql')
                    query = f'SELECT min({column}),max({column}) FROM {table}'
                else:
                    query=sql.SQL('SELECT min({col}),max({col}) FROM {schema}.{table}').format(
                        col=sql.Identifier(c.name),schema=sql.Identifier(self.schema.schema_name),table=sql.Identifier(c.table))
                lo,hi=conn.execute(query).fetchone()
                if lo is None or hi is None:
                    raise ValueError('Empty adjustable domain '+key)
                domains[key]={'min':float(lo),'max':float(hi),'step':1,'source':'live_min_max'}
        return domains

    def review(self,case,tx,*,final=False):
        executed = self.pool.physical_statements([s.sql for s in tx.statements]) if self.backend == 'mysql' else None
        r=self.model.request(review_prompt(self.schema,case,tx,self.references,backend=self.backend,executed=executed),{},ResourceReview,
                             purpose='final_review' if final else 'semantic_review',final=final,reasoning_effort='low')
        rejection=semantic_rejection(r.semantic_evaluation,0.)
        if rejection or not r.case_judgement.meaningful:
            raise ValueError(rejection or r.case_judgement.rejection_reason or 'Business purpose rejected')
        return r

    def bootstrap(self,index,feedback=None,parent=None):
        latest=None;current_feedback=feedback
        limit=self.policy.generation_attempts
        for attempt in range(limit):
            last_execution_failure=None
            try:
                if attempt:
                    self.budget.spend(Resource.REPAIR_ATTEMPTS,purpose='initial_or_redesign_repair')
                self.event('proposal_start',family=index,attempt=attempt,reason=(feedback or {}).get('reason'))
                context=generation_context(self.schema,self.history,self.objective,self.seed+index*100+attempt,current_feedback,
                                           backend=self.backend)
                reasoning='low' if (index==0 and attempt==0) or parent is not None or attempt>0 else 'disabled'
                prompt = generation_prompt(self.benchmark, self.backend, self.objective.metric)
                proposal = self.model.request(prompt, context, ResourceProposal,
                                              purpose='fresh_generation', reasoning_effort=reasoning)
                latest=proposal.model_dump()
                contract_changes=[]
                if parent is not None:
                    if proposal.business_intent.strip()!=parent['base'].business_intent.strip():
                        proposal.business_intent=parent['base'].business_intent
                    proposal,contract_changes=inherit_contract_descriptions(parent['base'].business_closure,proposal)
                changes=contract_changes
                proposal,_=complete_declared_keys(proposal,self.schema)
                proposal,alias_changes=distinct_physical_aliases(proposal)
                proposal,range_changes=propagate_authorized_ranges(proposal,self.schema)
                changes+=alias_changes+range_changes
                proposal,linked=complete_linked_ranges(proposal,self.schema)
                validate_outer_scopes(proposal,self.schema)
                case,tx=hydrate(proposal,self.schema,[],1.,self.objective.midpoint,f'resource-{index}',resolve_join_lineage=True)
                case.proposal_normalizations.extend(changes+linked)
                if parent is not None:
                    freeze_contract(parent['base'].business_closure,tx.business_closure)
                try:
                    axes=bind_axes(proposal.range_authorities,tx,self.schema,self.domains(case),
                                   require_both=True)
                except ValueError as exc:
                    raise ValueError(str(exc)+skill_text('refinement/resources', 'invalid_axis')) from exc
                ranges=authorized_ranges(tx,axes)
                fp=structure_key([s.sql for s in tx.statements],ranges)
                exact_fp=structure_key([s.sql for s in tx.statements],[])
                if fp in self.known or exact_fp in self.exact_known:
                    raise ValueError(skill_text('refinement/resources', 'duplicate_structure'))
                review=self.review(case,tx)
                quality=score(review,[s.sql for s in tx.statements],ranges,self.references,self.policy.score_weights)
                family={'index':index,'proposal':proposal,'base':tx,'case':case,'axes':axes,'review':review,
                        'score':quality,'observations':[],'visited':set(),'contested':False,'failed_probes':0,
                        }
                self.families.append(family)
                self.event('candidate_admitted',family=index,proposal=proposal.model_dump(),transaction=tx.model_dump(),
                           review=review.model_dump(),s_score=quality,normalizations=changes+linked,
                           bounds={s:vars(a) for s,a in axes.items()})
                widths={s:int(axes[s].width) if s in axes else 1 for s in ('read','write')}
                for narrowing in range(3):
                    try:
                        self.probe(family,widths)
                        self.known.add(fp)
                        self.exact_known.add(exact_fp)
                        return family
                    except (psycopg.errors.QueryCanceled,TimeoutError) as exc:
                        self.note_numeric_failure(family,widths,exc)
                        last_execution_failure=getattr(exc,'resource_failed_execution',None)
                        if narrowing<2 and axes:
                            widths={s:max(1,round(w/4)) for s,w in widths.items()}
                            self.event('timeout_narrow',family=index,widths=widths)
                        else:
                            break
                raise ValueError('Initial workload still times out after range narrowing')
            except BudgetExhausted:
                raise
            except ModelRequestError as exc:
                if exc.fatal:
                    raise
                error=str(exc)
                latest=self.last_raw_proposal or latest
            except Exception as exc:
                error=f'{type(exc).__name__}: {exc}'
                last_execution_failure=getattr(exc,'resource_failed_execution',None) or last_execution_failure
            self.errors.append({'family':index,'stage':'bootstrap','error':error})
            self.event('proposal_failed',family=index,error=error)
            current_feedback={**(feedback or {}),'task_kind':'validity_repair','error':error,
                              'latest_unfrozen_proposal':latest,
                              'latest_failed_execution':last_execution_failure,
                              'instruction': skill_text('refinement/resources', 'validity_repair')}
        return None

    def probe(self,family,widths):
        key=tuple(widths[s] for s in ('read','write'))
        family['visited'].add(key)
        self.budget.spend(Resource.OPTIMIZATION_TRIALS,purpose='resource_control_probe')
        axes=family['axes']
        tx,case=apply_widths(family['base'],family['case'],self.schema,axes,widths)
        try:
            measurement=self.pool.measure(tx,self.policy.search_instance)
        except Exception as exc:
            exc.resource_failed_execution={
                'widths':dict(widths),'sql':[s.sql for s in tx.statements],
                'statement_index':getattr(exc,'resource_statement_index',None),
                'statement_kind':getattr(exc,'resource_statement_kind',None),
                'error':f'{type(exc).__name__}: {exc}',
                'interpretation':'Actual failed scope after any narrowing; no successful resource measurement.'}
            raise
        record={'family':family,'widths':dict(widths),'measurement':measurement,'tx':tx,'case':case}
        family['observations'].append(record);self.archive.append(record)
        self.event('measured',family=family['index'],widths=widths,
                   metric_value=measurement[self.objective.field],read_time_ratio=measurement['read_time_ratio'],
                   measurement=measurement,checks=self.objective.checks(measurement))
        return record

    def valid_records(self):
        records=list(self.archive)
        families={id(r['family']):r['family'] for r in self.archive}
        records.extend(r for f in families.values() for r in f['observations'] if r.get('is_confirmation'))
        return self.current_records([r for r in records if not r['family']['contested']])

    def current_records(self,records):
        current={}
        for record in records:
            family=record['family']
            if id(family) not in current:
                rows,_=current_response_window(family['observations'],self.objective)
                current[id(family)]={id(row) for row in rows}
        return [r for r in records if id(r) in current[id(r['family'])]]

    def decision_measurement(self,record):
        current,_=current_response_window(record['family']['observations'],self.objective)
        repeated=[r for r in current if r['widths']==record['widths']
                  and r['measurement'].get('instance')==record['measurement'].get('instance')]
        return pool_repeated_observations(repeated)[0]['measurement'] if repeated else record['measurement']

    def latest_paired_measurement(self,record):
        current,_=current_response_window(record['family']['observations'],self.objective)
        repeated=[r for r in current if r['widths']==record['widths']
                  and r['measurement'].get('instance')==record['measurement'].get('instance')]
        return repeated[-1]['measurement'] if repeated else record['measurement']

    @staticmethod
    def numeric_trials(family):
        return sum(not r.get('is_confirmation',False) for r in family['observations'])+family['failed_probes']

    def best(self,records=None):
        return min(self.valid_records() if records is None else self.current_records(records),
                   key=lambda r:self.objective.rank(self.decision_measurement(r),r['family']['score']['value']),default=None)

    def search_best(self,records=None):
        return min(self.valid_records() if records is None else self.current_records(records),
                   key=lambda r:self.objective.search_rank(self.decision_measurement(r),r['family']['score']['value']),default=None)

    def next_confirmation_candidate(self):
        eligible=[r for r in self.valid_records()
                  if (r['family']['index'],tuple(r['widths'][s] for s in ('read','write'))) not in self.confirmed_keys
                  and self.close_to_target(self.decision_measurement(r))
                  and r['family']['review'].semantic_evaluation.semantic_strength_score>=self.policy.semantic_threshold]
        return self.best(eligible)

    def close_to_target(self, measurement):
        if self.objective.is_point and self.policy.early_read_error_pp is not None:
            return self.objective.close_to_point(measurement,self.policy.early_read_error_pp)
        return self.objective.attained(measurement)

    def initial_slot_due(self, active, since_initial):
        if since_initial != 2:
            return since_initial > 2
        if not active or active['contested'] or not active['observations']:
            return True
        if active['review'].semantic_evaluation.semantic_strength_score < self.policy.semantic_threshold:
            return True
        best=self.search_best(active['observations'])
        return self.objective.search_rank(self.decision_measurement(best))[0] > 1.25

    def recover_active_family(self):
        ready=[f for f in self.families if f['observations'] and not f['contested']]
        unexhausted=[f for f in ready if self.numeric_trials(f)<self.policy.trials_per_structure
                     and f['failed_probes']<3 and not f.get('numeric_exhausted')]
        choices=unexhausted or ready
        return min(choices,key=lambda f:self.objective.search_rank(self.decision_measurement(self.search_best(f['observations'])),f['score']['value']),default=None)

    def choose_numeric_family(self,current):
        if self.numeric_trials(current)<3 and not current['contested']:
            return current
        ready=[f for f in self.families if f['observations'] and not f['contested']
               and not f.get('numeric_exhausted') and f['failed_probes']<3
               and self.numeric_trials(f)<self.policy.trials_per_structure]
        return min(ready,key=lambda f:self.objective.search_rank(self.decision_measurement(self.search_best(f['observations'])),f['score']['value']),default=current)

    def choose_replan_parent(self,current):
        best=self.search_best()
        return best['family'] if best is not None else current

    def note_numeric_failure(self,family,widths,error):
        family['failed_probes']+=1
        if isinstance(error,(TimeoutError,psycopg.errors.QueryCanceled)):
            kind=getattr(error,'resource_statement_kind',None)
            sides={'SELECT':('read',),'UPDATE':('write',)}.get(kind,('read','write'))
            limits=family.setdefault('timeout_probe_ceilings',{})
            for side in sides:
                limits[side]=min(limits.get(side,widths[side]),max(1,widths[side]//2))

    def numeric_probe_axes(self,family):
        limits=family.get('timeout_probe_ceilings',{})
        widths={side:min(axis.max_width,limits.get(side,axis.max_width))
                for side,axis in family['axes'].items()}
        return {s:SimpleNamespace(max_width=widths.get(s,1)) for s in ('read','write')}

    def replacement_feedback(self,parent,reason):
        previous=self.search_best(parent['observations'])
        return {'task_kind':'explicit_candidate_replacement','reason':reason,
                'previous_business_intent':previous['tx'].business_intent,
                'previous_sql':[s.sql for s in previous['tx'].statements],
                'latest_measured_evidence':self.latest_paired_measurement(previous),
                'latest_independent_business_review':parent['review'].model_dump(),
                'unresolved_review_conflict':parent.get('review_conflict_error'),
                'instruction': skill_text('refinement/resources', 'replacement')}

    def confirm(self,record):
        f=record['family']
        self.confirmed_keys.add((f['index'],tuple(record['widths'][s] for s in ('read','write'))))
        try:
            review=self.review(record['case'],record['tx'],final=True)
        except ValueError as exc:
            f['contested']=True
            f['review_conflict_error']=str(exc)
            self.event('review_conflict',family=f['index'],error=str(exc))
            return None
        semantic=review.semantic_evaluation.semantic_strength_score
        evidence=[]
        with self.pool.exclusive():
            for instance in self.policy.confirmation_instances:
                self.event('confirmation_instance_start',family=f['index'],instance=instance)
                measured=self.pool.measure(record['tx'],instance,final=True)
                evidence.append(measured)
                self.event('confirmation_instance_complete',family=f['index'],instance=instance,
                           metric_value=measured[self.objective.field],read_time_ratio=measured['read_time_ratio'])
        checks, valid, passed = evaluate_confirmation(
            evidence, semantic, self.objective, self.policy, self.close_to_target)
        final_score=score(review,[s.sql for s in record['tx'].statements],
                          authorized_ranges(f['base'],f['axes']),self.references,self.policy.score_weights)
        f['review']=review
        f['score']=final_score
        value={'family':f['index'],'widths':record['widths'],'instances':evidence,'checks':checks,
               'all_instances_pass':passed,'all_groups_pass':passed,
               'valid_confirmation':valid,
               'scope':'same_instance' if len(set(self.policy.confirmation_instances))==1 else 'cross_instance',
               'semantic_score':semantic,'review':review.model_dump(),'s_score':final_score}
        self.confirmations.append(value)
        self.event('confirmed' if passed else 'confirmation_miss',family=f['index'],confirmation=value)
        f['observations'].extend({**record,'measurement':m,'is_confirmation':True}
                                 for m in evidence if m['instance']==self.policy.search_instance)
        current,resets=current_response_window(f['observations'],self.objective)
        if resets and resets[-1]['start_observation']>=len(f['observations'])-len(evidence):
            self.event('response_model_reset',family=f['index'],evidence=resets[-1],
                       current_observations=len(current),
                       interpretation='Earlier evidence preserved; numerical model relearns from the confirmed response shift. Budgets and visited scopes unchanged.')
        return value

    def redesign_feedback(self,family,diagnosis):
        best=self.search_best(family['observations'])
        return redesign_feedback(family, diagnosis, best, self.latest_paired_measurement(best))

    def run(self):
        final_record=None;final_confirmation=None;replans=0;next_initial=0;active=None;since_initial=0
        try:
            while self.budget.available(Resource.OPTIMIZATION_TRIALS)>0:
                best=self.next_confirmation_candidate()
                if best:
                    if (self.budget.available(Resource.DB_EXECUTIONS)<self.policy.budget_policy().final_db_executions or
                        self.budget.available(Resource.LLM_REQUESTS)<self.policy.budget_policy().final_llm_requests):
                        break
                    confirmation=self.confirm(best)
                    if confirmation and confirmation['all_instances_pass']:
                        final_record=best;final_confirmation=confirmation;break
                initial_due=self.initial_slot_due(active,since_initial)
                if next_initial<self.policy.initial_candidates and since_initial==2 and not initial_due:
                    self.event('near_target_refinement_priority',family=active['index'],
                               reason='one_budgeted_refinement_before_next_initial_slot')
                if active is None or (next_initial<self.policy.initial_candidates and initial_due):
                    if next_initial<self.policy.initial_candidates:
                        active=self.bootstrap(len(self.families))
                        next_initial+=1;since_initial=0
                        if active is None and next_initial>=self.policy.initial_candidates:
                            active=self.recover_active_family()
                    elif active is None:
                        active=self.recover_active_family()
                        if active is None:
                            if replans>=self.policy.max_replans or self.budget.available(Resource.LLM_REQUESTS)<3:
                                break
                            replans+=1
                            self.event('replan',reason='no_initial_candidate_admitted')
                            active=self.bootstrap(len(self.families),{
                                'task_kind':'explicit_candidate_replacement',
                                'last_errors':self.errors[-3:],
                                'instruction': skill_text('refinement/resources', 'invalid_initial')})
                if active is None:
                    continue
                if next_initial>=self.policy.initial_candidates:
                    chosen=self.choose_numeric_family(active)
                    if chosen is not active:
                        self.event('candidate_switch',family=chosen['index'],previous_family=active['index'],
                                   reason='best_measured_joint_target_after_entry_exploration')
                        active=chosen
                inputs=(active['observations'],self.numeric_probe_axes(active),self.objective,active['visited'])
                widths,diagnosis=suggestion(*inputs)
                if active['review'].semantic_evaluation.semantic_strength_score<self.policy.semantic_threshold:
                    widths=None
                    diagnosis={'reason':'business_utility_requires_structural_improvement',
                               'review':active['review'].model_dump(),
                               'instruction': skill_text('refinement/resources', 'weak_utility')}
                if self.numeric_trials(active)>=self.policy.trials_per_structure or active['failed_probes']>=3 or active['contested']:
                    widths=None
                    diagnosis={'reason':'structure_trial_limit_or_repeated_failure','prior':diagnosis}
                if widths is None:
                    active['numeric_exhausted']=True
                    if next_initial<self.policy.initial_candidates:
                        active=None;continue
                    if replans>=self.policy.max_replans or self.budget.available(Resource.LLM_REQUESTS)<3:
                        break
                    self.event('replan',family=active['index'],reason=diagnosis.get('reason'))
                    parent=self.choose_replan_parent(active)
                    if parent is not active:
                        self.event('redesign_parent_selected',family=parent['index'],
                                   last_explored_family=active['index'],reason='best_valid_measured_family')
                        diagnosis={'reason':'selected_best_valid_family_for_replanning',
                                   'parent_observation_count':len(parent['observations']),
                                   'parent_target_checks':self.objective.checks(self.decision_measurement(self.search_best(parent['observations'])))}
                    replans+=1
                    if parent['contested']:
                        feedback=self.replacement_feedback(parent,'unresolved_business_review_conflict')
                        active=self.bootstrap(len(self.families),feedback)
                    elif replans%2:
                        feedback=self.redesign_feedback(parent,diagnosis)
                        active=self.bootstrap(len(self.families),feedback,parent)
                    else:
                        feedback=self.replacement_feedback(parent,diagnosis.get('reason'))
                        active=self.bootstrap(len(self.families),feedback)
                    if active is None:
                        if replans<self.policy.max_replans:
                            replans+=1
                            active=self.bootstrap(len(self.families),self.replacement_feedback(parent,'contract_redesign_failed'))
                    continue
                self.event('numeric_proposal',family=active['index'],widths=widths,diagnosis=diagnosis)
                try:
                    self.probe(active,widths)
                except BudgetExhausted:
                    raise
                except Exception as exc:
                    self.note_numeric_failure(active,widths,exc)
                    self.errors.append({'family':active['index'],'stage':'probe','error':str(exc)})
                    self.event('probe_failed',family=active['index'],error=str(exc),
                               statement_kind=getattr(exc,'resource_statement_kind',None),
                               timeout_probe_ceilings=active.get('timeout_probe_ceilings'))
                since_initial+=1
        except BudgetExhausted as exc:
            self.event('budget_exhausted',error=str(exc))
        finally:
            if final_record is None:
                best=self.next_confirmation_candidate() or self.best()
                if best is not None:
                    try:
                        confirmation=self.confirm(best)
                        if confirmation:
                            final_record=best;final_confirmation=confirmation
                    except Exception as exc:
                        self.errors.append({'stage':'final_confirmation','error':str(exc)})
                        self.event('final_confirmation_failed',error=str(exc))
            result=self.report(final_record,final_confirmation,replans)
            save(self.output/'result.json',result, report=True)
            self.model.close()
        return result

    def report(self,selected,confirmation,replans):
        best=self.best()
        joint=self.search_best()
        def export(r):
            estimate=self.decision_measurement(r)
            return {'family':r['family']['index'],
                    'widths':r['widths'],'measurement':r['measurement'],
                    'search_estimate':{k:estimate[k] for k in
                 dict.fromkeys(('cpu_utilization_percent_one_core','rss_anon_mean_mib',
                                self.objective.field,'read_time_ratio'))},
                    'sql':[s.sql for s in r['tx'].statements],'business_intent':r['tx'].business_intent,
                    'business_closure':r['tx'].business_closure.model_dump(),
                    's_score':r['family']['score'],'semantic_review':r['family']['review'].model_dump(),
                    'contested':r['family']['contested']}
        success=bool(confirmation and confirmation['all_instances_pass'])
        selected_output=export(selected) if selected else None
        if selected_output and self.backend == 'mysql':
            selected_output['executed_sql']=self.pool.physical_statements(selected_output['sql'])
        if selected_output and confirmation:
            selected_output['s_score']=confirmation['s_score']
            selected_output['semantic_review']=confirmation['review']
        state=('MEASURED' if self.objective.is_point else 'SUCCESS') if success else 'BEST_EFFORT' if selected else 'NO_CONFIRMED_RESULT'
        return {'engine':ENGINE_NAME,'method':self.method,'status':state,
                'objective':self.objective.describe(),'configuration':self.policy.describe(),
                'selected':selected_output,'confirmation':confirmation,
                'confirmation_attempts':self.confirmations,
                'best_search_observation':export(best) if best else None,
                'best_joint_search_observation':export(joint) if joint else None,
                'archive':[export(r) for r in self.archive],'errors':self.errors,
                'replans_used':replans,'budget':self.budget.snapshot(),'wall_sec':time.monotonic()-self.started,
                'success_definition':(
                    'The three-group mean must meet the resource and read-time error limits. '
                    if self.objective.is_point and self.policy.early_read_error_pp is not None
                    else 'For a point target report measured error. ' if self.objective.is_point
                    else 'Resource tolerance and read-time interval required in every confirmation group. ')
                    +'Business correctness, effective work and rollback required; semantic score >= threshold.',
                'interpretation':'One search per target is exploratory, not an estimated success probability.'}
