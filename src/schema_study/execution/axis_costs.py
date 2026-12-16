"""Scenario planning only. Never read or mutate a resource ledger here."""
from math import ceil


def split_hours(hours, maximum=22):
    """Round up to hours, partition with no tiny final segment."""
    count = ceil(hours / maximum)
    return [3600 * ceil(hours / count)] * count if count else []


def forecast(stats, group, cell):
    """Rates include overhead unless explicitly decomposed. Ratios are not timings."""
    if group not in 'ABC' or len(group) != 1:
        raise ValueError('Unknown formal approach')
    if group == 'C':
        enc = stats['encoder_by_condition']
        train = lambda name: enc[name]['biored/train']['processed_tokens_with_window_overlap']['total']
        baseline = sum(train(f'E2/P{i}') for i in range(3)) / 3
        ratio = train(cell) / baseline
        # Observed updates, and the rest of the training allocations. Estimate
        # development from the measured allocation throughput. Keep overhead separate.
        # The only large-schema observation is one 16-example E5 update
        # and its strict replay, not two independent full training runs.
        length = train(cell) / 18725
        anchor = baseline / 18725
        share = max(0, min(1, (length-anchor)/(282567/16-anchor)))
        large = 11710 * ((53.555 + 49.46) / 2)
        updates = 55913 * min(1, ratio) + share * (large - 55913)
        scale = max(1, ratio ** .06)
        dev = 60070 / 8.505
        residual = (200340 / 3) - 55913 - dev
        final = 13710 / 3
        low = .90 * updates + dev + residual + final
        high = 1.25 * (max(updates, 55913*ratio) + dev + residual + final) * scale
        train_parts = split_hours((max(updates, 55913*ratio) + dev + residual) * 1.25 * scale / 3600)
        evaluation_parts = split_hours(max(2,final * 1.5 / 3600))
        overhead = 'Training interpolates to one long update and its replay. Development approximated from final throughput. Residual includes publication, loading, validation and any estimation error. Final costs include startup.'
    else:
        train = {r['condition']:r['sequence']['total'] for r in stats['qwen_training']}
        ratio = train[cell] / train['E2/P3']
        evaluation = {(r['condition'],r['split']):r['input'] for r in stats['qwen_evaluation']}
        splits = ['biored/test','bc8/bc8']
        if group == 'B':
            splits.append('biored/dev')
        n = sum(evaluation[cell,s]['count'] for s in splits)
        ratio_eval = sum(evaluation[cell,s]['total'] for s in splits)/sum(evaluation['E2/P3',s]['total'] for s in splits)
        # Zero-shot uses only successful later partitions, distinct from adapter runs.
        rate = 95702/31247 if group=='B' else (7075+45517+54133)/(1794+10898+10916)
        base = 42040 if group=='B' else 0
        updates = base * ratio
        dev = residual = 0
        final = n * rate * (.65 + .35*ratio_eval)
        low = .90 * (base*(.3+.7*ratio) + n*rate*(.85+.15*ratio_eval))
        high = 1.25 * (base*max(ratio,ratio**1.22) + n*rate*max(1,ratio_eval))
        train_parts = split_hours(1.25*base*max(ratio,ratio**1.22)/3600)
        evaluation_parts = split_hours(1.25*n*rate*max(1,ratio_eval)/3600)
        overhead = 'Allocation-inclusive rates. B development is part of final inference. A has no development set. No separate startup charge.'
    central = updates + dev + residual + final
    return {'group':group, 'cell':cell, 'training_work_ratio':ratio if group!='A' else None,
            'seconds':{'low':min(low,central),'central':central,'conservative':max(high,central)},
            'components_seconds':{'training':updates,'epoch_development':dev,'other_training':residual,'final':final},
            'allocation_plan_seconds':{'train':train_parts,'evaluate':evaluation_parts},
            'maximum_requested_seconds':sum(train_parts+evaluation_parts),
            'limitations':overhead, 'gpu_execution_authorised':False}
