"""SQL identity, scope evidence and schema facts for semantic review."""
import json
import math

from Generation.tools.config import skill_text

_SEMANTIC_AUDIT_GUIDANCE = skill_text('review/business', 'early_audit')


def semantic_audit_guidance(tx, schema):
    """Advisory, non-mutating AST facts for BOTH initial and final review prompts.

    Keep query blocks separate so join fan-out and distinct-count rollups can
    be reviewed without guessing cardinalities or imposing a business meaning.
    """
    import sqlglot
    from sqlglot import exp
    from sqlglot.errors import SqlglotError

    def sql(node):
        return node.sql(dialect='postgres', comments=False) if node is not None else None

    statements = []
    for index, statement in enumerate(tx.statements):
        fact = {'statement_index': index, 'kind': statement.kind, 'query_blocks': []}
        statements.append(fact)
        try:
            root = sqlglot.parse_one(statement.sql, read='postgres')
        except SqlglotError as error:
            fact['ast_unavailable'] = str(error)
            continue
        blocks = list(root.find_all(exp.Select, exp.Update))
        block_ids = {id(block): i for i, block in enumerate(blocks)}

        def source(node):
            if node is None:
                return None
            if isinstance(node, exp.Subquery):
                return {'alias': node.alias, 'alias_columns': node.alias_column_names,
                        'query_blocks': [block_ids[id(b)] for b in node.find_all(exp.Select)]}
            return {'sql': sql(node), 'alias': node.alias_or_name}

        for block in blocks:
            nodes = list(block.walk(prune=lambda n: n is not block and isinstance(n, exp.Query)))
            local_ids = {id(n) for n in nodes}

            def local_ancestor(node, kind):
                ancestor = node.find_ancestor(kind)
                return ancestor if ancestor is not None and id(ancestor) in local_ids else None

            parent = block.find_ancestor(exp.Select, exp.Update)
            owner = block.parent
            from_clause = block.args.get('from_')
            group = block.args.get('group')
            aggregates = []
            for node in nodes:
                if not isinstance(node, exp.AggFunc):
                    continue
                argument = node.args.get('this')
                alias = local_ancestor(node, exp.Alias)
                aggregates.append({
                    'function': node.sql_name(), 'sql': sql(node),
                    'argument': sql(argument),
                    'distinct_arguments': [sql(a) for a in argument.expressions]
                        if isinstance(argument, exp.Distinct) else [],
                    'projection_alias': alias.alias if alias is not None else None,
                    'filter': sql(local_ancestor(node, exp.Filter)),
                    'enclosing_window': sql(local_ancestor(node, exp.Window)),
                })
            fact['query_blocks'].append({
                'block_id': block_ids[id(block)], 'kind': type(block).__name__,
                'parent_block_id': block_ids.get(id(parent)),
                'relation_alias': owner.alias if isinstance(owner, (exp.CTE, exp.Subquery)) else None,
                'relation_alias_columns': owner.alias_column_names
                    if isinstance(owner, (exp.CTE, exp.Subquery)) else [],
                'from': source(from_clause.this) if from_clause is not None else None,
                'joins': [{'source': source(join.this), 'side': join.side, 'kind': join.kind,
                           'on': sql(join.args.get('on')),
                           'using': [sql(c) for c in join.args.get('using') or []]}
                          for join in nodes if isinstance(join, exp.Join)],
                'group_by': [sql(e) for e in group.expressions] if group is not None else [],
                'group_clause': sql(group), 'where': sql(block.args.get('where')),
                'having': sql(block.args.get('having')),
                'projections': [{'output': p.alias_or_name,
                                 'expression': sql(p.this if isinstance(p, exp.Alias) else p)}
                                for p in block.expressions] if isinstance(block, exp.Select) else [],
                'aggregates': aggregates,
                'update_target': sql(block.this) if isinstance(block, exp.Update) else None,
                'assignments': [{'target': sql(a.this), 'expression': sql(a.expression),
                                 'source_columns': sorted({sql(c) for c in a.expression.find_all(exp.Column)})}
                                for a in block.expressions if isinstance(a, exp.EQ)]
                               if isinstance(block, exp.Update) else [],
            })
    touched = {table for statement in tx.statements for table in statement.tables}
    facts = {
        'caveat': skill_text('review/business', 'ast_caveat'),
        'claims_to_check': skill_text('review/business', 'claims_to_check'),
        'complete_primary_keys': {t.name: [f'{t.name}.{c.name}' for c in t.columns if c.is_primary_key]
                                  for t in schema.tables if not touched or t.name in touched},
        'foreign_keys': [{'column': f'{c.table}.{c.name}', 'references': c.foreign_key_to,
                          'group': c.foreign_key_group} for c in schema.columns
                         if c.foreign_key_to and (not touched or c.table in touched)],
        'statements': statements,
    }
    return _SEMANTIC_AUDIT_GUIDANCE + '\nSEMANTIC AST FACTS=' + json.dumps(facts, ensure_ascii=False, separators=(',', ':'))


def resolve_identity(column, schema):
    """Lexical CTE/derived-table lineage of direct keys; no inferred formulas."""
    from sqlglot import exp
    from sqlglot.optimizer.scope import Scope, traverse_scope

    from Generation.range_tuning.ranges import resolve_projected_identity
    root = column
    while root.parent is not None:
        root = root.parent
    if not isinstance(root, exp.Select) or (root.args.get('with_') and root.args['with_'].args.get('recursive')):
        return resolve_projected_identity(column, schema)
    scopes = {id(s.expression): s for s in traverse_scope(root)}
    metadata = {f'{c.table}.{c.name}' for c in schema.columns}
    def resolve(c, depth=0):
        if depth > 8:
            return None
        block = c.find_ancestor(exp.Select)
        scope = scopes.get(id(block))
        if scope is None:
            return None
        sources = scope.selected_sources
        names = [c.table] if c.table else list(sources)
        found = []
        for name in names:
            entry = sources.get(name)
            if entry is None:
                continue
            source = entry[1]
            if isinstance(source, exp.Table):
                key = f'{source.name}.{c.name}'
                if key in metadata:
                    found.append(key)
            elif isinstance(source, Scope) and isinstance(source.expression, exp.Select):
                projection = [p for p in source.expression.expressions if p.alias_or_name == c.name]
                if len(projection) == 1:
                    expression = projection[0].this if isinstance(projection[0], exp.Alias) else projection[0]
                    if isinstance(expression, exp.Column):
                        identity = resolve(expression, depth+1)
                        if identity:
                            found.append(identity)
        return found[0] if len(found) == 1 else None
    return resolve(column)


def complete_declared_keys(proposal, schema):
    """Complete only already-declared entity keys. Unknown keys remain errors."""
    proposal = proposal.model_copy(deep=True)
    metadata = {f'{c.table}.{c.name}': c for c in schema.columns}
    declared = proposal.business_closure.root_keys
    if any(k not in metadata or not metadata[k].is_primary_key for k in declared):
        return proposal, []
    entities = {metadata[k].table for k in declared}
    complete = [f'{c.table}.{c.name}' for c in schema.columns if c.table in entities and c.is_primary_key]
    added = [k for k in complete if k not in declared]
    if added:
        proposal.business_closure.root_keys = sorted(set(declared+added))
    return proposal, added


def scope_facts(case):
    rows = [e for e in case.scope_plan if e.get('adjustable')]
    comparisons = []
    for read in (e for e in rows if e.get('side') == 'read'):
        for write in (e for e in rows if e.get('side') == 'write'):
            if read.get('column') == write.get('column'):
                try:
                    rl, ru, wl, wu = map(float, (read['lower'], read['upper'], write['lower'], write['upper']))
                except (TypeError, ValueError, KeyError):
                    continue
                if not all(math.isfinite(v) for v in (rl, ru, wl, wu)):
                    continue
                comparisons.append({'physical_column': read['column'],
                    'read_interval': [rl, ru], 'write_interval': [wl, wu],
                    'read_interval_contains_write_interval': rl <= wl <= wu <= ru})
    return '\nDETERMINISTIC RANGE FACTS='+json.dumps({'comparisons': comparisons,
        'caveat': skill_text('review/business', 'scope_containment')})
