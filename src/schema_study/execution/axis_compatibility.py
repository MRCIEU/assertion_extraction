"""One-shot technical checks for the frozen supervised axes."""
import math
from pathlib import Path
from .experiment_governance import read_bound, verify_checkpoint_receipts
from .resource_contract import digest, require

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


def run_long_input(gate, root):
    """No test labels, held-out predictions, second update or checkpoint promotion."""
    import torch
    from transformers import get_linear_schedule_with_warmup
    from .efficiency_validation import (Meter, boundary, encoder_comparison, encoder_predictions, persist)
    from .model_validation import tensor_digest, memory
    from schema_study.extraction.joint_extraction import (
        load_runtime, _load_checkpoint, _save_checkpoint, _capture_rng, checkpoint_header, atomic_json)
    from schema_study.models.exact_inputs import ExactEncoderInputs
    from schema_study.models.evaluation_reuse import ExactEvaluationReuse
    from schema_study.models.joint_encoder import check_encoder_limits, encode_document, joint_loss
    p = gate.case
    co, cfg = p['condition'], p['configuration']
    s = cfg['scientific']
    require(s['effective_batch_size'] == 16 and s['epochs'] == 10, 'Wrong training schedule')
    meter = Meter()
    torch.cuda.reset_peak_memory_stats()
    with meter.phase('load', True):
        model, tok = load_runtime(co, cfg, p['paths'], gate, training=True)
    exact = ExactEncoderInputs(tok, max_length=s['window_length'], overlap=s['window_overlap'])

    def encode(row, cached=True):
        x = exact(row) if cached else encode_document(tok, row, max_length=512, overlap=64)
        require(digest(x) == row['encoder_input_digest'], 'Window identity mismatch')
        n = check_encoder_limits(x, cfg['runtime'])['logical_context_tokens']
        return x, n, len(x['windows']) + len(x['schema_windows'])

    model.eval()
    require(all(v.dtype == torch.float32 for v in model.parameters()), 'FP32 weights required')
    with torch.no_grad(), meter.phase('capacity_only', True):
        gate(co, 'evaluate', cfg)
        x, n, count = encode(p['unlabelled_longest'])
        require((n, count) == (3974, 9), 'Longest input mismatch')
        require(all(torch.isfinite(t).all().item() for t in model(x)), 'Nonfinite forward')
    capacity = memory(torch)
    del x

    def fresh():
        named = list(model.named_parameters())
        groups = [dict(params=[v for k, v in named if (('norm' in k.lower() or 'bias' in k.lower()) == skip)],
                       weight_decay=0. if skip else s['weight_decay']) for skip in (False, True)]
        opt = torch.optim.AdamW(groups, lr=s['learning_rate'], betas=tuple(s['betas']), eps=s['epsilon'])
        return opt, get_linear_schedule_with_warmup(opt, math.floor(11710*s['warmup_ratio']), 11710)

    def capture():
        rng = _capture_rng(torch)
        kind, values, *tail = rng['numpy']
        rng['numpy'] = (kind, values.tolist(), *tail)
        return dict(parameters=tensor_digest(model.state_dict()), optimizer=tensor_digest(opt.state_dict()),
                    scheduler=tensor_digest(schedule.state_dict()), rng=tensor_digest(rng),
                    lr=schedule.get_last_lr(), step=schedule.last_epoch)

    boundary(gate, 'training_update', 90)
    torch.cuda.reset_peak_memory_stats()
    model.train()
    opt, schedule = fresh()
    opt.zero_grad(set_to_none=True)
    losses, sizes = [], []
    with meter.phase('complete_update', True):
        for row in p['training']:
            gate(co, 'train', cfg)
            x, length, windows = encode(row)
            sizes.append((length, windows))
            with meter.phase('forward', True), torch.autocast('cuda', dtype=torch.bfloat16):
                loss = joint_loss(model(x), row['target'], row['entity_labels'], row['predicate_labels'])
            require(torch.isfinite(loss).item(), 'Nonfinite loss')
            losses.append(loss.item())
            with meter.phase('backward', True):
                (loss / 16).backward()
        require(max(sizes) == (3797, 9), 'Longest training row absent')
        with meter.phase('optimiser', True):
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), s['gradient_clip_norm'])
            require(torch.isfinite(norm).item() and norm.item() > 0, 'Invalid gradient')
            opt.step()
            schedule.step()
            opt.zero_grad(set_to_none=True)
    train_memory = memory(torch)
    boundary(gate, 'checkpoint_write', 120)
    binding = digest(['isolated-update', gate.plan['panel']])
    order = digest([x['example_id'] for x in p['training']])
    h = checkpoint_header(binding, 1, 0, 16, 11710, order)
    before = capture()
    with meter.phase('write', True):
        path = _save_checkpoint(root/'isolated', h, model, opt, schedule, 'C', torch, restricted_state=True)
    del opt, schedule
    with torch.no_grad():
        next(model.parameters()).zero_()
    opt, schedule = fresh()
    with meter.phase('restore', True):
        loaded = _load_checkpoint(path, binding, 11710, order, model, opt, schedule, 'C', torch, restricted_state=True)
    require(loaded == h and before == capture() and before['step'] == 1, 'State restoration failed')
    del opt, schedule
    model.eval()
    reports = {}
    for mode in ('original', 'document'):
        torch.cuda.reset_peak_memory_stats()
        cache = None if mode == 'original' else ExactEvaluationReuse(
            model, before['parameters'], max_documents=32, window_batch_size=1, pad_token_id=tok.pad_token_id)
        rec = []
        with torch.no_grad(), meter.phase(mode, True):
            for r in p['development']:
                boundary(gate, 'encoder_evaluation', 10)
                gate(co, 'evaluate', cfg)
                x, _, _ = encode(r, cache is not None)
                y = model(x) if cache is None else cache.forward(x, cache_document=True, source_identity=r['source_sha256'])
                require(all(t.dtype == torch.float32 and torch.isfinite(t).all().item() for t in y), 'Invalid logits')
                rec.append(dict(example_id=r['example_id'], logits=[t.tolist() for t in y],
                                prediction=encoder_predictions(y, r, s['relation_threshold'])))
            persist(root/(mode+'.PRIVATE.json'), rec, meter)
        reports[mode] = dict(records=rec, memory=memory(torch), examples_per_second=32/meter.seconds[mode])
    comparison = encoder_comparison(reports['original']['records'], reports['document']['records'])
    report = dict(comparison=comparison, restored=True, isolated=True, state=before, header=h,
                  sizes=sizes, losses=losses, capacity=capacity, training_memory=train_memory,
                  timings=meter.report(), evaluation=reports, gradient_norm=norm.item(),
                  accepted=comparison['accepted'])
    atomic_json(root/'ACCEPTANCE.PRIVATE.json', report)
    return report
