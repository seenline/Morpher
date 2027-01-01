"""Preserve the accepted business purpose when redesigning a resource candidate."""




from Generation.tools.config import skill_text


def freeze_contract(before, after):
    a,b=before.model_dump(),after.model_dump()
    for key in a:
        if key=='source_columns':
            if not set(a[key])<=set(b[key]):
                raise ValueError('Redesign removed mandatory source dependencies')
        elif a[key]!=b[key]:
            raise ValueError('Redesign changed frozen business contract: '+key)


def inherit_contract_descriptions(before, proposal):
    """Keep the accepted lifecycle/scope promises as the redesign's authority.

    SQL is unchanged here. Hydration, exact remaining-contract checks and the
    independent review must validate it against these original promises.
    """
    names=('lifecycle_before','lifecycle_after','scope_rationale')
    restored={name:getattr(before,name) for name in names
              if getattr(proposal.business_closure,name)!=getattr(before,name)}
    if not restored:
        return proposal, []
    value=proposal.model_copy(deep=True)
    value.business_closure=value.business_closure.model_copy(update=restored)
    return value,[{'action':'inherit_frozen_contract_descriptions','fields':list(restored)}]


def redesign_feedback(family, diagnosis, best, measurement):
    tx=best['tx']
    return {'reason':'resource_control_exhausted','diagnosis':diagnosis,
            'task_kind':'performance_redesign','frozen_business_closure':family['base'].business_closure.model_dump(),
            'business_intent':tx.business_intent,'previous_sql':[s.sql for s in tx.statements],
            'latest_measured_evidence':measurement,
            'latest_independent_business_review':family['review'].model_dump(),
            'unresolved_review_conflict':family.get('review_conflict_error'),
            'instruction': skill_text('refinement/resources', 'redesign')}
