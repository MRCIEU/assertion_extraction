"""Measured multi-unit allocation proposals, preserving atomic recovery boundaries."""
import math
from schema_study.execution.resource_contract import digest, require


def pack_waves(units, measurements, *, allocation_limit_seconds, planning_margin, stop_margin_seconds):
    """Keep source order. Evidence is exact per unit and full execution identity.

    A new wave pays one load and one build per prefix group. Oversized units and
    missing evidence remain visible; this function never resamples or submits.
    """
    require(type(allocation_limit_seconds) is int and allocation_limit_seconds > 0 and allocation_limit_seconds % 60 == 0, 'Verified whole-minute BP1 limit required')
    require(math.isfinite(planning_margin) and planning_margin >= 1, 'Explicit planning margin required')
    require(0 <= stop_margin_seconds < allocation_limit_seconds, 'Invalid stop allowance')
    require(len({u['planned_unit_id'] for u in units}) == len(units), 'Duplicate work units')
    result = []; current = None
    for unit in units:
        key = unit['planned_unit_id']; m = measurements.get(key)
        if m is None:
            result.append({'unit_ids': [key], 'state': 'awaiting_measurement', 'seconds': None, 'execution_authorised': False})
            current = None
            continue
        require(m.get('accepted') is True and m.get('evidence_sha256'), 'Unaccepted timing evidence')
        require(m['execution_identity'] == unit['execution_identity'], 'Timing identity differs')
        require(m['mode'] == unit['mode'], 'Timing execution mode differs')
        require(m['token_sequence_identity'] == unit['token_sequence_identity'], 'Timing population differs')
        for field in ('load_seconds', 'generation_seconds', 'publication_seconds', 'prefix_build_seconds', 'cache_copy_seconds'):
            require(type(m[field]) in (int, float) and math.isfinite(m[field]) and m[field] >= 0, 'Missing measured timing')
        group = unit.get('prefix_group')
        fixed = m['load_seconds']
        variable = m['generation_seconds'] + m['publication_seconds'] + m['cache_copy_seconds']
        isolated = math.ceil((fixed + variable + m['prefix_build_seconds']) * planning_margin + stop_margin_seconds)
        if isolated > allocation_limit_seconds:
            result.append({'unit_ids': [key], 'state': 'oversized_requires_explicit_boundary_review',
                           'seconds': isolated, 'execution_authorised': False})
            current = None
            continue
        compatible = current is not None and current['execution_identity'] == unit['execution_identity'] and current['mode'] == unit['mode'] and current['load_seconds'] == fixed
        increment = variable + (m['prefix_build_seconds'] if not compatible or group not in current['prefix_groups'] else 0)
        if not compatible or math.ceil((current['measured_seconds'] + increment) * planning_margin + stop_margin_seconds) > allocation_limit_seconds:
            current = {'unit_ids': [], 'request_ids': [], 'execution_identity': unit['execution_identity'],
                       'mode':unit['mode'],
                       'load_seconds': fixed, 'measured_seconds': fixed, 'prefix_groups': [],
                       'evidence_sha256': [], 'state': 'proposed_not_approved', 'execution_authorised': False}
            result.append(current)
            increment = variable + m['prefix_build_seconds']
        current['unit_ids'].append(key); current['request_ids'].extend(unit['request_ids'])
        current['measured_seconds'] += increment
        if group not in current['prefix_groups']: current['prefix_groups'].append(group)
        current['evidence_sha256'].append(m['evidence_sha256'])
        current['seconds'] = math.ceil(current['measured_seconds'] * planning_margin + stop_margin_seconds)
        current['walltime_seconds'] = math.ceil(current['seconds'] / 60) * 60
        require(current['walltime_seconds'] <= allocation_limit_seconds, 'Minute rounding exceeds verified limit')
        current['planning_margin'] = planning_margin
        current['stop_margin_seconds'] = stop_margin_seconds
        current['ordered_membership_sha256'] = digest(current['request_ids'])
    require([x for w in result for x in w['unit_ids']] == [u['planned_unit_id'] for u in units], 'Packing lost or reordered units')
    return {'version': 'production-waves-v1', 'waves': result, 'unit_count': len(units),
            'max_concurrency': 1, 'automatic_retry': False, 'execution_authorised': False}
