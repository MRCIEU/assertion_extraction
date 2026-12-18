"""Disabled main-axis proposals. No ledger writes or scheduler calls."""
from math import ceil, isfinite
from schema_study.design.joint_contract import identity

CELLS = tuple(['E2.P' + str(k) for k in range(4)] +
              ['E' + str(k) + '.P3' for k in (0, 1, 3, 4, 5)])
MAIN = frozenset('formal-v2.' + g + '.' + cell for g in 'ABC' for cell in CELLS)


def milestone(cid):
    if cid not in MAIN:
        raise ValueError('Off axis')
    _, g, e, p = cid.split('.')
    if e in ('E4','E5'):
        return 27
    if e == 'E2' or g == 'C':
        return 15
    return 21


def partitions(rows, width):
    """Reproduce the runtime hash partition rule, retaining frozen order."""
    if type(width) is not int or width < 1 or not rows:
        raise ValueError('Invalid width or population')
    if any(len({x[k] for x in rows}) != len(rows) for k in ('example_id','candidate_id')):
        raise ValueError('Duplicate population')
    parts = [[] for _ in range(width)]
    for x in rows:
        parts[int(identity(x['candidate_id']),16) % width].append(x['example_id'])
    if not all(parts):
        raise ValueError('Empty partition')
    return [dict(method='candidate-sha256-mod-v1', index=k, count=width,
                 expected_records=len(ids), expected_ids_sha256=identity(ids))
            for k, ids in enumerate(parts)]


def plan_limits(seconds, cap=75600, margin=900):
    """Size independent requests for review. Keep publication time within every cap."""
    if not isfinite(seconds) or seconds < 0 or not 0 < margin < cap or cap % 60:
        raise ValueError('Invalid resource estimate')
    if not seconds:
        return []
    n = ceil(seconds / (cap-margin))
    return [60 * ceil((seconds/n + margin)/60)] * n


def continuation(review, predecessor, remaining, seconds, previously_asked=0, attempts=0):
    """One proposed normal suffix only. Never classify failed jobs as pauses."""
    if (review['state'] != 'paused_at_request_boundary' or
            predecessor.get('state') != 'settled' or
            predecessor['accounting']['state'] != 'COMPLETED' or
            not predecessor['job_id'] or attempts or previously_asked or
            not 0 < seconds <= remaining or review['executable'] or
            review['remaining'] <= 0 or review['processed'] + review['remaining'] != review['expected'] or
            len(set(review['pending_ids'])) != len(review['pending_ids']) or
            len(review['pending_ids']) != review['remaining'] or
            identity(review['pending_ids']) != review['pending_ids_sha256']):
        raise ValueError('No normal continuation')
    return dict(executable=False, predecessor=predecessor['job_id'], evidence=review['receipt'],
                requests=review['remaining'], request_hash=review['pending_ids_sha256'],
                max_attempts=1, seconds=seconds, automatic_retry=False)
