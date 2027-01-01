"""Prepare, repair and apply authorized ranges for resource candidates."""

from typing import Annotated, Literal

import sqlglot
from pydantic import Field, StringConstraints
from sqlglot import exp
from sqlglot.optimizer.scope import traverse_scope

from Generation.initial_generation.candidate import (
    _sql_guards,
    business_errors,
    prepare_case,
    record_authority,
    validate_case,
)
from Generation.tools.models import (
    BusinessClosureContract,
    FocusedOperation,
    FocusedProposal,
    RangeAuthority,
    RangeLocator,
)
from Generation.range_tuning.ranges import occurrences

from Generation.semantic_review.resource_score import structure_key
from Generation.semantic_review.semantics import quantity_unit_violations, redundant_join_violations


def distinct_physical_aliases(proposal):
    """Separate physical aliases from derived aliases without rewriting SQL logic.

    A legal expression such as (SELECT ... FROM order_line ol) ol was misread
    by a global alias map. Resolve each SELECT scope lexically and give its
    physical sources unique aliases. Correlations follow lexical parent scopes.
    A canonical-structure certificate must match before accepting the edit.
    """
    result=proposal.model_copy(deep=True);audit=[]
    for index,operation in enumerate(result.operations):
        root=sqlglot.parse_one(operation.sql,read='postgres')
        scopes=list(traverse_scope(root))
        if isinstance(root,exp.Update):
            scopes=[]
            for query in root.find_all(exp.Select):
                if query.find_ancestor(exp.Select) is None:
                    scopes.extend(traverse_scope(query))
        owners={id(s.expression):s for s in scopes}
        all_names={n.this for n in root.find_all(exp.Identifier)}
        mapping={};updates=[];counter=0
        for scope in scopes:
            mapping[id(scope)]={}
            for alias,(node,source) in scope.selected_sources.items():
                if not isinstance(source,exp.Table):
                    continue
                while f'_resource_relation_{counter}' in all_names:
                    counter+=1
                name=f'_resource_relation_{counter}';counter+=1
                mapping[id(scope)][alias]=(name,node)
        for column in root.find_all(exp.Column):
            if not column.table:
                continue
            scope=owners.get(id(column.find_ancestor(exp.Select,exp.Union)))
            while scope is not None:
                if column.table in scope.sources:
                    if column.table in mapping[id(scope)]:
                        name,node=mapping[id(scope)][column.table]
                        if column.db or column.catalog:
                            if (node.alias or column.table!=node.name or
                                column.db!=node.db or column.catalog!=node.catalog):
                                raise ValueError('Cannot certify schema-qualified column before alias renaming: '+column.sql())
                        updates.append((column,name))
                    break
                scope=scope.parent
        if not any(mapping.values()):
            continue
        for column,name in updates:
            column.set('table',exp.to_identifier(name))
            column.set('db',None)
            column.set('catalog',None)
        for entries in mapping.values():
            for name,node in entries.values():
                node.set('alias',exp.TableAlias(this=exp.to_identifier(name)))
        rewritten=root.sql(dialect='postgres')
        try:
            equivalent=structure_key([operation.sql])==structure_key([rewritten])
        except (ValueError,sqlglot.errors.SqlglotError):
            continue
        if not equivalent:
            raise ValueError('Alias rewrite failed structural equivalence certification')
        if rewritten!=operation.sql:
            audit.append({'action':'certified_lexical_alias_renaming','statement_index':index,
                          'renamed_sources':sum(len(v) for v in mapping.values()),
                          'certificate':'identical alias-normalized AST fingerprint with all literals preserved'})
            operation.sql=rewritten
    return result,audit


ColumnRef = Annotated[str, StringConstraints(pattern=r'^[A-Za-z_][A-Za-z_0-9]*\.[A-Za-z_][A-Za-z_0-9]*$')]

class ResourceLocator(RangeLocator):
    column: ColumnRef

class ResourceAuthority(RangeAuthority):
    bindings: list[ResourceLocator] = Field(min_length=1)

class ResourceClosure(BusinessClosureContract):
    root_keys: list[ColumnRef] = Field(min_length=1)
    source_columns: list[ColumnRef] = Field(min_length=1)
    write_targets: list[ColumnRef] = Field(min_length=1)

class ResourceOperation(FocusedOperation):
    kind: Literal['SELECT', 'UPDATE']

class ResourceProposal(FocusedProposal):
    business_closure: ResourceClosure
    operations: list[ResourceOperation] = Field(min_length=2)
    range_authorities: list[ResourceAuthority] = Field(min_length=2, max_length=2)


def resource_sql_guards(transaction, case, schema, relation_resolver=None):
    """Check resource SQL and recognize native PostgreSQL JSON report functions.

    This sqlglot version parses them as Anonymous. Their presence is not opaque
    user code; their arguments, relationships and business usefulness still pass
    every other static check and the independent semantic review.
    """
    errors = _sql_guards(transaction, case, schema, relation_resolver=relation_resolver)
    for index, statement in enumerate(transaction.statements):
        if statement.kind != 'SELECT':
            continue
        roots = sqlglot.parse(statement.sql, read='postgres')
        if len(roots) != 1 or not isinstance(roots[0], exp.Select):
            continue
        functions = list(roots[0].find_all(exp.Anonymous))
        if functions and all(
            f.name.lower() in {'jsonb_agg', 'jsonb_build_object', 'jsonb_build_array'}
            and not isinstance(f.parent, exp.Dot) for f in functions
        ):
            message = f'statement {index}: opaque function cannot be statically validated'
            errors = [error for error in errors if error != message]
    return errors


def hydrate(proposal, schema, history, target, ratio, identifier, *, resolve_join_lineage=False, preserve_sql=False):
    case, tx, resolver, closure_errors = prepare_case(
        proposal, schema, target, ratio, identifier, max_statements=max(2, len(proposal.operations)),
        resolve_join_lineage=resolve_join_lineage, preserve_sql=preserve_sql)
    sql = [s.sql for s in tx.statements]
    checks = resource_sql_guards(tx, case, schema, relation_resolver=resolver)
    checks += business_errors(case, tx, schema, closure_errors)
    checks += quantity_unit_violations(sql, schema) + redundant_join_violations(sql)
    validate_case(case, checks)
    for authority in proposal.range_authorities:
        record_authority(case, authority, coupled=getattr(proposal, 'coupled_ranges', False))
        for b in authority.bindings:
            matches = [x for x in occurrences(tx, b.column, schema) if x['statement_index'] == b.statement_index]
            if not matches:
                raise ValueError(f'{b}: expected conjunctive WHERE BETWEEN; ON/HAVING are not adjustable locators')
            for occurrence in matches:
                case.scope_plan.append({'side': authority.side, 'column': b.column,
                    'lower': occurrence['lower'], 'upper': occurrence['upper'], 'adjustable': True,
                    'statement_index': b.statement_index,'between_index':occurrence['between_index'],
                    'query_block_index':occurrence['query_block_index']})
    return case, tx
