"""One-shot technical checks for the frozen supervised axes."""
import math
from pathlib import Path
from .experiment_governance import read_bound, verify_checkpoint_receipts
from .resource_contract import require

CONTRACT = 'supervised-axis-compatibility/1'
MODES = ('original', 'pretokenised', 'batch2')
FIELDS = ('request_id', 'input_sha256', 'generated_ids', 'raw', 'finish_reason', 'output_complete', 'parsed')


def validate(plan):
    p = read_bound(plan['panel'])
    co = p['condition']
    cid = co['condition_id']
    enc = cid == 'formal-v2.C.E3.P3'
    require(enc or cid in {'formal-v2.B.E2.P' + str(i) for i in range(3)}, 'Unknown technical case')
    require(p['version'] == 'axis-technical-panel/1' and plan['benchmark'] == (
        'encoder-rtx' if enc else 'qwen-adapter'), 'Wrong panel or hardware')
    require(plan['modes'] == (['original', 'document'] if enc else list(MODES)), 'Unexpected modes')
    links = p['source_bindings']
    original = read_bound(links['reference'])
    parent = read_bound(links['plan'])
    specs = read_bound(parent['mode_specs']['evaluate'])
    require(parent['condition'] == co and p['configuration'] == read_bound(links['configuration'])
            and specs[0]['paths'] == p['paths'] and specs[0]['config_ref'] == links['configuration']
            and specs[0]['bundle_ref'] == links['bundle']
            and read_bound(specs[0]['asset_receipt_ref'])['files'] == p['assets'], 'Science drift')
    dev = p['development']
    require(len(dev) == len({x['example_id'] for x in dev}) == (32 if enc else 16)
            and len(original['development']) == len(dev), 'Panel count')
    for a, b in zip(dev, original['development']):
        require(a['condition_id'] == cid and a['dataset'] == 'biored' and a['split'] == 'dev'
                and all(a[k] == b[k] for k in ('candidate_id','entity_a_id','entity_b_id','source_sha256')),
                'Development correspondence')
    require(p['limits'] == dict(requests=65 if enc else 48, training_examples=16 if enc else 0,
                                training_steps=int(enc), prefix_builds=0), 'Counter mismatch')
    if enc:
        v = read_bound(p['readiness'])['conditions'][cid]
        longest = p['unlabelled_longest']
        require(v['peak_logical'] == 3974 and v['peak_windows'] == 9
                and read_bound(v['plan']) == parent and longest['dataset'] == 'bc8'
                and longest['condition_id'] == cid and 'target' not in longest and 'assertion_ids' not in longest,
                'Unlabelled capacity probe differs')
        require(len(p['training']) == len({x['example_id'] for x in p['training']}) == 16
                and all(x['dataset'] == 'biored' and x['split'] == 'train' and x['condition_id'] == cid
                        for x in p['training']) and read_bound(links['training_configuration']) == p['configuration']
                and read_bound(parent['evaluation_reuse']['validation_panel'])['development'] == dev,
                'Isolated update scope changed')
    else:
        model = read_bound(p['accepted_model'])
        require(model['condition_id'] == cid and model['config_ref'] == links['configuration']
                and Path(p['adapter']) == Path(model['checkpoint']) / 'adapter'
                and p['configuration']['runtime']['max_new_tokens'] == 384, 'Wrong final adapter')
        verify_checkpoint_receipts(model, co, p['configuration'])
    return p


def compare(rows, reference, actual):
    keys = [r['example_id'] for r in rows]
    require(len(set(keys)) == len(keys) == len(reference) == len(actual) == 16, 'Missing records')
    for records in (reference, actual):
        require([r['request_id'] for r in records] == keys, 'Order or identity changed')
    return all(all(x[k] == y[k] for k in FIELDS) for x, y in zip(reference, actual))


def feasibility(result, panel, startup):
    """Conservative planning screen, not a tail bound or scientific acceptance."""
    from statistics import mean
    rows = panel['development']
    reference = result['original']['records']
    lengths = [len(r['qwen_input_ids']) for r in rows]
    base = mean(lengths)
    require(0 <= startup < 1200 and len(rows) == 16, 'Invalid startup estimate')
    inventory = [panel['inventory'][s]['input'] for s in ('biored/dev','biored/test','bc8/bc8')]
    population_mean = sum(x['total'] for x in inventory) / sum(x['count'] for x in inventory)
    worst = max(x['max'] for x in inventory)
    p95 = max(x['p95'] for x in inventory)
    modes = {}
    for mode in MODES:
        r = result[mode]
        exact = compare(rows, reference, r['records'])
        gen = [len(x['generated_ids']) for x in r['records']]
        require(all(0 < n <= 384 for n in gen), 'Generation length')
        require(len(r['batch_seconds']) == (8 if mode == 'batch2' else 16)
                and all(math.isfinite(t) and t > 0 for t in r['batch_seconds']), 'Timing coverage')
        require(sum(r['batch_seconds']) <= r['end_to_end_seconds_with_warmup'] + 1e-5, 'Timer mismatch')
        per = r['end_to_end_seconds_with_warmup'] / 16
        # Charge a tail mix, one long generation in 200, and 10% operating variability.
        infl = 1.10 * max(1., (.95 * population_mean + .04 * p95 + .01 * worst) / base, (.995 * mean(gen) + .005 * 384) / mean(gen))
        stress = [startup + n * per * infl + 900 for n in (19523, 19349)]
        modes[mode] = dict(seconds_per_request=per, exact=exact, stress_seconds=stress,
                           longest_input=worst, panel_max=max(lengths), max_generation=max(gen),
                           excess_seconds=[max(0, x - 75600) for x in stress],
                           eligible=exact and max(stress) <= 75600 and max(gen) < 384)
    if not modes['pretokenised']['exact']:
        modes['batch2']['eligible'] = False
    return modes
