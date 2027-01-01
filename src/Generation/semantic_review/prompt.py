"""Build the independent semantic review, including business and novelty evidence."""
import json
from Generation.initial_generation.candidate import build_compact_review_prompt
from Generation.tools.config import skill_text
from Generation.semantic_review.lineage import scope_facts, semantic_audit_guidance
from Generation.semantic_review.semantics import synchronized_scope_evidence

from Generation.initial_generation.prompts import COLUMN_SEMANTICS

def review_prompt(schema,case,tx,references,*,backend='postgres',executed=None):
    refs=[{k:r[k] for k in ("id","business_intent","business_closure")} for r in references]
    pg = skill_text('review/resources', 'postgres')
    dialect = pg if backend == 'postgres' else (
        skill_text('review/resources', 'mysql')+json.dumps(executed,ensure_ascii=False)+'\n')
    return (dialect
        + build_compact_review_prompt(schema,case,tx) + scope_facts(case) + semantic_audit_guidance(tx,schema)
        + '\nVERIFIED_SYNCHRONIZED_SCOPE_FACTS='+json.dumps(synchronized_scope_evidence(schema,case,tx),ensure_ascii=False)
        + (COLUMN_SEMANTICS if schema.schema_name == 'chbenchmark' else '')
        + skill_text('review/resources', 'evaluation')+json.dumps(refs,ensure_ascii=False))
