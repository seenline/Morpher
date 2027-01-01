"""Score clarity and novelty against the benchmark history."""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass

import sqlglot
from pydantic import BaseModel, Field
from sqlglot import exp
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.scope import Scope, traverse_scope

from Generation.initial_generation.candidate import CompactReviewResponse


def unparen(node):
    while isinstance(node, exp.Paren):
        node = node.this
    return node


def assignment_targets(assignment):
    if not isinstance(assignment, exp.EQ):
        raise ValueError("UPDATE assignments must use column = value")
    left = assignment.this
    targets = left.expressions if isinstance(left, exp.Tuple) else [unparen(left)]
    if not targets or any(not isinstance(c, exp.Column) or c.table or c.db or c.catalog for c in targets):
        raise ValueError("UPDATE targets must be unqualified physical column names or a list of such names")
    return tuple(targets)


def is_row_constructor(node):
    return (isinstance(node, exp.Anonymous) and isinstance(node.this, str)
            and node.name.upper() == "ROW" and not isinstance(node.parent, exp.Dot))


@dataclass(frozen=True, order=True)
class AdjustableRange:
    """Position in the parsed ORIGINAL SQL, supplied by validated controls."""
    statement_index: int
    between_index: int

    def __post_init__(self):
        if any(type(v) is not int or v < 0 for v in (self.statement_index, self.between_index)):
            raise ValueError("range positions must be nonnegative integers")


def _roots(sqls):
    roots = []
    for sql in sqls:
        parsed = sqlglot.parse(sql, read="postgres")
        if len(parsed) != 1 or not isinstance(parsed[0], (exp.Select, exp.Update)):
            raise ValueError("novelty supports one SELECT or UPDATE per statement")
        roots.append(parsed[0])
    if not roots:
        raise ValueError("transaction SQL is missing")
    return roots


def _mask_ranges(roots, ranges):
    for ref in set(ranges):
        try:
            node = list(roots[ref.statement_index].find_all(exp.Between))[ref.between_index]
        except IndexError as exc:
            raise ValueError("adjustable range does not exist") from exc
        if not isinstance(node.this, exp.Column) or any(
            not isinstance(node.args.get(key), (exp.Literal, exp.Neg))
            for key in ("low", "high")
        ):
            raise ValueError("adjustable range must have a column and numeric literal bounds")
        for key in ("low", "high"):
            bound = node.args[key]
            literal = bound.this if isinstance(bound, exp.Neg) else bound
            if not isinstance(literal, exp.Literal) or not literal.is_number:
                raise ValueError("only numeric adjustable bounds may be masked")
        parent = node.parent
        while parent is not None and not isinstance(parent, (exp.Where, exp.Select, exp.Update)):
            if not isinstance(parent, (exp.And, exp.Paren)):
                raise ValueError("adjustable range must be a conjunctive WHERE predicate")
            parent = parent.parent
        if not isinstance(parent, exp.Where):
            raise ValueError("adjustable range must be inside WHERE")
        node.set("low", exp.Var(this="__agt_adjustable_lower__"))
        node.set("high", exp.Var(this="__agt_adjustable_upper__"))


def _read_form(root):
    """Expose UPDATE bindings to SQLGlot's SELECT scope analyser."""
    if isinstance(root, exp.Select):
        return "SELECT", root
    supported = {"this", "expressions", "from_", "where", "with_"}
    if any(value is not None and key not in supported for key, value in root.args.items()):
        raise ValueError("unsupported UPDATE clause in structural fingerprint")
    target = root.this
    if not isinstance(target, exp.Table):
        raise ValueError("UPDATE target must be a table")
    assignments = [item.copy() for item in root.expressions]
    for assignment in assignments:
        for column in assignment_targets(assignment):
            column.set("table", exp.to_identifier(target.alias_or_name))
        if is_row_constructor(unparen(assignment.expression)):
            assignment.set("expression", exp.Tuple(expressions=[x.copy() for x in unparen(assignment.expression).expressions]))
    query = exp.Select(expressions=assignments).from_(target.copy())
    if source := root.args.get("from_"):
        query.set("joins", [exp.Join(this=source.this.copy(), kind="CROSS")])
    for key in ("where", "with_"):
        if root.args.get(key) is not None:
            query.set(key, root.args[key].copy())
    return "UPDATE", query


def _canonical(root, schema):
    kind, query = _read_form(root)
    query = qualify(query, dialect="postgres", schema=schema, expand_stars=False,
                    quote_identifiers=False, validate_qualify_columns=False)
    scopes = list(traverse_scope(query))
    scope_ids = {id(scope): i for i, scope in enumerate(scopes)}
    owners = {id(scope.expression): scope for scope in scopes}
    outputs, sources = {}, {}
    for scope in scopes:
        names = list(scope.outer_columns) or [p.alias_or_name for p in scope.expression.selects]
        outputs[id(scope)] = {name: f"_out_{i}" for i, name in enumerate(names)
                              if name and names.count(name) == 1}
        sources[id(scope)] = {
            name: (f"_s{scope_ids[id(scope)]}_r{i}", node, source)
            for i, (name, (node, source)) in enumerate(scope.selected_sources.items())
        }
    for column in list(query.find_all(exp.Column)):
        owner = column.find_ancestor(exp.Select, exp.Union)
        scope = owners.get(id(owner))
        if scope is None:
            raise ValueError("cannot resolve column scope")
        binding_scope, binding = scope, None
        if column.table:
            while binding_scope is not None:
                binding = sources[id(binding_scope)].get(column.table)
                if binding:
                    break
                binding_scope = binding_scope.parent
            if binding is None:
                raise ValueError("cannot resolve qualified column binding")
            alias, _, source = binding
            column.set("table", exp.to_identifier(alias))
            column.set("db", None)
            column.set("catalog", None)
            if isinstance(source, Scope) and column.name in outputs[id(source)]:
                column.set("this", exp.to_identifier(outputs[id(source)][column.name]))
        elif column.name in outputs[id(scope)] and column.find_ancestor(exp.Order):
            column.set("this", exp.to_identifier(outputs[id(scope)][column.name]))
    for scope in scopes:
        for alias, node, source in sources[id(scope)].values():
            relation = node.parent if isinstance(node.parent, exp.Subquery) else node
            relation.set("alias", exp.TableAlias(this=exp.to_identifier(alias)))
            if isinstance(source, Scope) and isinstance(node, exp.Table):
                node.set("this", exp.to_identifier(f"_query_{scope_ids[id(source)]}"))
        parent = scope.expression.parent
        if isinstance(parent, exp.CTE):
            parent.set("alias", exp.TableAlias(this=exp.to_identifier(f"_query_{scope_ids[id(scope)]}")))
        projections = []
        for i, projection in enumerate(scope.expression.selects):
            if projection.is_star:
                projections.append(projection)
            else:
                value = projection.this if isinstance(projection, exp.Alias) else projection
                projections.append(exp.alias_(value, f"_out_{i}", copy=False))
        if isinstance(scope.expression, exp.Select):
            scope.expression.set("expressions", projections)
    return kind + ":" + query.sql(dialect="postgres", comments=False)


def structure_key(sqls, adjustable_ranges=(), *, schema=None):
    """Normalize SQL structure for equality checks; keep statement order."""
    roots = _roots(sqls)
    _mask_ranges(roots, adjustable_ranges)
    return tuple(_canonical(root, schema) for root in roots)


class IntentSimilarity(BaseModel):
    reference_id: str
    similarity: float = Field(ge=0, le=1)
    reason: str


class Clarity(BaseModel):
    entity_and_scope: float = Field(ge=0, le=1)
    requested_business_outcome: float = Field(ge=0, le=1)
    read_write_relationship: float = Field(ge=0, le=1)
    implementation_matches_purpose: float = Field(ge=0, le=1)
    explanation: str


class ResourceReview(CompactReviewResponse):
    purpose_clarity: Clarity
    reference_similarities: list[IntentSimilarity]


def authorized_ranges(tx, axes):
    ranges = []
    for axis in axes.values():
        for loc in axis.locators:
            i = loc["statement_index"]
            root = sqlglot.parse_one(tx.statements[i].sql, read="postgres")
            candidates = list(root.find_all(exp.Between))
            if 'between_index' in loc:
                position=loc['between_index']
                if candidates[position].sql(dialect='postgres')!=loc['predicate_sql']:
                    raise ValueError('Authorized predicate changed before fingerprinting')
                ranges.append(AdjustableRange(i,position))
                continue
            matches = [j for j,n in enumerate(candidates) if n.sql(dialect="postgres") == loc["predicate_sql"]]
            if len(matches) != 1:
                raise ValueError("Cannot fingerprint an ambiguous authorized range")
            ranges.append(AdjustableRange(i, matches[0]))
    return ranges


def features(sqls, ranges):
    roots = _roots(sqls)
    _mask_ranges(roots, ranges)
    out = Counter()
    for root in roots:
        kind = type(root).__name__
        canonical = _canonical(root, None).split(":",1)[1]
        parsed = sqlglot.parse_one(canonical, read="postgres")
        for node in parsed.walk():
            if isinstance(node, (exp.Identifier, exp.TableAlias, exp.Alias, exp.Var)):
                continue
            out[(kind, type(node).__name__)] += 1
            if node.parent and not isinstance(node.parent, (exp.Alias,exp.TableAlias)):
                out[(kind,type(node.parent).__name__,type(node).__name__)] += 1
            if isinstance(node, exp.Table):
                out[(kind,"table",node.name)] += 2
            if isinstance(node, exp.Column):
                out[(kind,"column",node.name)] += 1
            if isinstance(node, exp.Literal):
                out[(kind,"literal",node.this)] += 1
    return out


def jaccard(a, b):
    keys = set(a)|set(b)
    denominator = sum(max(a[k],b[k]) for k in keys)
    return sum(min(a[k],b[k]) for k in keys)/denominator if denominator else 1.


def reference_rows(history, ranges_path):
    annotations = json.loads(ranges_path.read_text(encoding="utf-8"))
    result=[]
    for row in history:
        sqls = [s["sql"] for s in row.get("sql_statements", [])]
        if not sqls:
            continue
        ranges = []
        for entry in annotations.get(row["transaction_id"], []):
            i = entry["statement_index"]
            if i >= len(sqls):
                continue
            root = sqlglot.parse_one(sqls[i], read="postgres")
            for j, predicate in enumerate(root.find_all(exp.Between)):
                if j == entry["between_index"] and predicate.sql(dialect="postgres") == entry["predicate"]:
                    ranges.append(AdjustableRange(i, j))
        result.append({"id":row["transaction_id"],"business_intent":row.get("business_intent"),
                       "business_closure":row.get("business_closure",{}),
                       "sql":sqls,"ranges":ranges,"structure":structure_key(sqls,ranges),
                       "features":features(sqls,ranges)})
    return result


def score(review, sqls, ranges, references, weights):
    expected={r["id"] for r in references}
    sims={r.reference_id:r for r in review.reference_similarities}
    if set(sims)!=expected or len(sims)!=len(review.reference_similarities):
        raise ValueError("s-score review must cover every frozen business reference exactly once")
    clarity=review.purpose_clarity.model_dump()
    clarity_value=sum(v for k,v in clarity.items() if k!="explanation")/4
    sql_features=features(sqls,ranges)
    pairs=[{"id":r["id"],"business_similarity":sims[r["id"]].similarity,
            "business_explanation":sims[r["id"]].reason,"sql_similarity":jaccard(sql_features,r["features"])}
           for r in references]
    components={"purpose_clarity":clarity_value,
                "purpose_diversity":1-max((p["business_similarity"] for p in pairs),default=1),
                "sql_diversity":1-max((p["sql_similarity"] for p in pairs),default=1)}
    return {"version":"s-score-v1", "value":sum(components[k]*weights[k] for k in components),
            "components":components,"weights":weights,"clarity_rubric":clarity,"comparisons":pairs,
            "reference_policy":"fixed input history; closest reference for diversity",
            "sql_metric":"weighted multiset Jaccard distance of alias-normalized AST features",
            "purpose_metric":"independent model rubric; not a calibrated probability",
            "reference_count":len(references)}
