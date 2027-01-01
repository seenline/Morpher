"""Prepare, repair and apply authorized ranges for resource candidates."""

import math
from collections import defaultdict

import sqlglot
from sqlglot import exp

from Generation.range_tuning.ranges import apply_bound_widths
from Generation.tools.models import (
    BoundAxis,
    RangeLocator,
)
from Generation.range_tuning.ranges import _RangeGraph, occurrences, range_identity



def complete_linked_ranges(proposal,schema):
    result=proposal.model_copy(deep=True);audit=[]
    for index,operation in enumerate(result.operations):
        root=sqlglot.parse_one(operation.sql,read='postgres')
        graph=_RangeGraph(root,schema)
        by_column=defaultdict(list)
        for occurrence in graph.ranges:
            by_column[occurrence['column']].append(occurrence)
        for authority in result.range_authorities:
            declared={b.column for b in authority.bindings if b.statement_index==index}
            additions=set()
            for column in declared:
                seeds=by_column[column]
                if any(s['bounds'] is None for s in seeds):
                    raise ValueError('A shared scope requires finite literal bounds: '+column)
                if seeds and len({s['bounds'] for s in seeds})!=1:
                    raise ValueError('Repeated physical column has different cohorts: '+column)
                for seed in seeds:
                    reachable=graph.reachable(seed['node'])
                    for other in graph.ranges:
                        if other['node'] not in reachable:
                            continue
                        if other['bounds']!=seed['bounds']:
                            raise ValueError('Equality-linked source has different bounds: '+other['column'])
                        if any(o['bounds']!=seed['bounds'] for o in by_column[other['column']]):
                            raise ValueError('One physical binding cannot mix different source cohorts')
                        if other['column'] not in declared:
                            additions.add(other['column'])
                if len(seeds)>1:
                    audit.append({'action':'bind_all_declared_shared_occurrences','statement_index':index,
                                  'column':column,'count':len(seeds),'bounds':list(map(str,seeds[0]['bounds']))})
            for column in sorted(additions):
                authority.bindings.append(RangeLocator(column=column,statement_index=index))
                audit.append({'action':'complete_linked_range_binding','statement_index':index,
                              'side':authority.side,'column':column,'proof':'lexical equality/full-grain graph'})
    return result,audit


def bind_axes(authorities,transaction,schema,domains,*,require_both=True):
    sides=[a.side for a in authorities]
    if len(set(sides))!=len(sides) or (require_both and sorted(sides)!=['read','write']):
        raise ValueError('Declare exactly one independent read axis and one write axis')
    axes={}
    for authority in authorities:
        kind='SELECT' if authority.side=='read' else 'UPDATE'
        expected={i for i,s in enumerate(transaction.statements) if s.kind==kind}
        if {b.statement_index for b in authority.bindings}!=expected:
            raise ValueError(f'{authority.side} must cover ALL {kind} statements')
        locators=[];intervals=[];seen=set()
        for binding in authority.bindings:
            key=(binding.column,binding.statement_index)
            if key in seen:
                raise ValueError('Duplicate physical binding')
            seen.add(key)
            found=[o for o in occurrences(transaction,binding.column,schema)
                   if o['statement_index']==binding.statement_index and o['kind']==kind]
            if not found:
                raise ValueError(f'{key}: no conjunctive WHERE BETWEEN; ON/HAVING are not adjustable locators')
            domain=domains.get(binding.column,{})
            minimum,maximum,step=domain.get('min'),domain.get('max'),domain.get('step',1)
            if minimum is None or maximum is None:
                raise ValueError('Missing live domain for '+binding.column)
            minimum,maximum,step=map(float,(minimum,maximum,step))
            for o in found:
                lo,hi=float(o['lower']),float(o['upper'])
                if not all(math.isfinite(v) for v in (lo,hi,minimum,maximum,step)) or step<=0 or not minimum<=lo<=hi<=maximum:
                    raise ValueError(f'{key}: range outside measured domain [{minimum},{maximum}]')
                intervals.append((lo,hi,step,maximum));locators.append(o)
        lo,hi,step,_=intervals[0]
        if any((a,b,c)!=(lo,hi,step) for a,b,c,_ in intervals):
            raise ValueError('A shared axis requires exactly identical interval bounds and units')
        maximum=min(v[3] for v in intervals)
        if maximum-lo<step:
            raise ValueError('Range has no scaling freedom')
        axes[authority.side]=BoundAxis(authority,lo,hi,maximum,step,locators)
    return axes


def _locate_range(root, locator, schema):
    node=list(root.find_all(exp.Between))[locator['between_index']]
    if not (isinstance(node.this,exp.Column) and range_identity(node.this,schema)==locator['column']
            and node.sql(dialect='postgres')==locator['predicate_sql']):
        raise ValueError('range binding changed or became ambiguous')
    return node


def apply_widths(base, case, schema, axes, widths):
    return apply_bound_widths(base, case, schema, axes, widths,
                              locate=_locate_range, max_statements=max(2, len(base.statements)))
