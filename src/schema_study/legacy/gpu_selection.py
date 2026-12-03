"""A100-first choice before a single submission; never switch a queued allocation."""
from schema_study.execution.resource_contract import require, timestamp


def select_inference(evidence, *, now, a100_window_seconds=900):
    require(0<=timestamp(now)-timestamp(evidence['captured_at'])<=60,'Stale scheduling evidence')
    require(evidence.get('already_submitted') is False,'Cannot switch a submitted workload')
    candidates=evidence['profiles']
    for name in ('a100','rtx3090'):
        require(candidates[name]['verified'] is True and candidates[name]['compatible'] is True,
                'Unverified compatible GPU profile')
        require(candidates[name]['allocation_seconds']==1200,'Inference bound changed')
    start={k:timestamp(v['estimated_start']) if v.get('estimated_start') else None for k,v in candidates.items()}
    a,r=start['a100'],start['rtx3090'];moment=timestamp(now)
    if a is not None and a-moment<=a100_window_seconds:
        return {'profile':'a100','reason':'A100 within approved scheduling window'}
    if r is not None and (a is None or r+1200<a+1200):
        return {'profile':'rtx3090','reason':'RTX3090 has earlier bounded completion outside A100 window'}
    return {'profile':'a100','reason':'Prefer A100; no verified earlier compatible fallback'}


def submit_selected(plans, evidence, repository, log_dir, *, now):
    """Exactly one inference proposal reaches the canonical resource transaction."""
    from schema_study.execution.runtime_binding import submit
    choice=select_inference(evidence,now=now)
    require(set(plans)=={'a100','rtx3090'},'Exact two compatible alternatives required')
    return {'selection':choice,'submission':submit(plans[choice['profile']],repository,log_dir)}


def allocation_overlap(first, second):
    """Observed overlap, never inferred from concurrent submission alone."""
    return max(0,min(first['end'],second['end'])-max(first['start'],second['start']))
