"""Central, model-free checks for an independently versioned semantic release.

No scheduler or authority writer lives here. The event owner supplies pinned
inputs, verifier callbacks from reviewed code and the canonical ledger snapshot.
"""
from collections import Counter
import json
from pathlib import Path
import re

from schema_study.execution.resource_contract import require, integer, timestamp
from schema_study.execution.runtime_binding import read_bound
from schema_study.formal_axis_extension.events import publish
from schema_study.semantics.semantic_evaluation import stable_hash
from schema_study.semantics.semantic_runtime import verify_results

SUPERSEDED = '79e9b3ac3f8a81d2e9729414d6292de9eb8d1d61d200bea136a930e8abcd0f74'
OLD_COMMIT = 'e2bfd0c19b0bdf8ae84937d2ec4fba524c014d16'
REQUESTS = dict(diagnostics=48, controls_source=8, controls_judge=32,
                pilot_source=48, pilot_judge=122)
PHASES = (3600, 10800)
GROUPS = Counter(cross_sentence=4, same_sentence=4)


def inspect_package(reference, *, commit, approved_hash, protocol, verify):
    """The caller pins clean Git HEAD, the independent hash and protocol separately."""
    require(re.fullmatch('[0-9a-f]{40}', commit) and commit != OLD_COMMIT
            and reference['sha256'] == approved_hash != SUPERSEDED,
            'Wrong or retired release')
    package = read_bound(reference)
    require(package['commit'] == commit and package['enabled'] is False
            and package['protocol'] == protocol and protocol != 'fixed-evidence-judgement/1'
            and package['binding'] == 'semantic-task-v2'
            and package['design_possible'] is True, 'Wrong scientific revision')
    require(package['automatic_retry'] is False and package['requeue'] is False
            and package['maximum_open'] == 1 and set(package['contracts']) == set(REQUESTS)
            and tuple(package['limits']) == PHASES, 'Wrong campaign limits')
    budgets = [0, 0]
    for name, contract in package['contracts'].items():
        maximum, tokens, seconds = contract['limits']
        require(contract['version'] == protocol and contract['stage'] == name
                and integer(maximum, name, 1) <= REQUESTS[name]
                and (name.endswith('judge') or maximum == REQUESTS[name]),
                'Unapproved stage or request count')
        integer(tokens, 'generation bound', 1)
        budgets[int(name.startswith('pilot'))] += integer(seconds, name, 1)
    require(sum(budgets) == package['maximum_seconds']
            and all(x <= y for x, y in zip(budgets, PHASES)), 'Phase ceiling exceeded')
    # A scientific adapter must verify the package independently, including
    # original text correspondence, token hashes and the actual control strata.
    panel = verify(package)
    require(len(panel) == 56 and len({x['key'] for x in panel}) == 56
            and all(x['reference_positive'] is True for x in panel)
            and Counter(x['group'] for x in panel[:8]) == GROUPS,
            'Expected eight positive controls and a distinct positive pilot')
    require([x['source_key'] for x in panel] == [
        q['cache_key'] for k in ('controls_source', 'pilot_source')
        for q in read_bound(read_bound(package['verified_inputs'][k])['requests'])
    ], 'Source case order differs')
    return package


def stage_input(reference, stage, *, prior=None, release=None, receipts=None, replay=None, used=()):
    """Return the candidate owner binding only. Never regenerate a missing parent."""
    package = read_bound(reference)
    require(reference['sha256'] != SUPERSEDED and package['commit'] != OLD_COMMIT
            and package['design_possible'] is True and stage in REQUESTS, 'Ineligible package')
    pilot = stage.startswith('pilot')
    require(pilot == (release is not None), 'Wrong pilot decision scope')
    if pilot:
        require(receipts and callable(replay), 'Missing scientific replay')
        pilot_decision(package, release, receipts=receipts, replay=replay)
    derived = stage.endswith('judge')
    require(derived == (prior is not None), 'Incorrect source dependency')
    if derived:
        parent = read_bound(prior)
        require(parent['stage'] == stage.replace('judge', 'source')
                and parent['package'] == stable_hash(package)
                and parent['receipt']['accepted_by_owner'] is True
                and parent['receipt']['state'] == 'settled'
                and parent['receipt'].get('release') == release
                and read_bound(parent['inventory'])['frozen'] is True,
                'Unverified source evidence')
        if not read_bound(parent['next_requests']):
            require(parent['skip_empty'] is True, 'Invalid empty derivation')
            return None
        spec = read_bound(parent['spec'])
        require(spec['requests'] == parent['next_requests'] and not parent['skip_empty'],
                'Different derived inputs')
    else:
        spec = read_bound(package['verified_inputs'][stage])
    rows = read_bound(spec['requests'])
    keys = [q['cache_key'] for q in rows]
    maximum, tokens, seconds = package['contracts'][stage]['limits']
    require(spec['stage'] == stage and spec['version'] == package['protocol']
            and spec['preparation_verified'] is True and spec['complete'] is False
            and 0 < len(rows) <= maximum <= REQUESTS[stage]
            and (derived or len(rows) == REQUESTS[stage])
            and len(set(keys)) == len(keys) == len(spec['contexts']) == len(spec['items'])
            and not set(keys).intersection(used), 'Repeated or unverified request set')
    for row, item, context in zip(rows, spec['items'], spec['contexts']):
        kind = row['protocol']['kind']
        require(kind in (('support','completeness') if derived else
                         ('diagnostic',) if stage == 'diagnostics' else ('source',)),
                'Request in wrong stage')
        require(len(context) == 2 and row['protocol']['maximum'] == tokens
                and integer(row['input_tokens'], 'input tokens', 1) + tokens <= 32768,
                'Generation or context limit changed')
        require(row['input_ids_sha256'] == item['input_sha256']
                and row['cache_key'] == item['item_id'] and row['input_tokens'] == item['input_tokens']
                and item['target_tokens'] == 0 and item['output_tokens_max'] == tokens
                and item['condition'] == dict(dataset=context[0], split=context[1],
                    entity='not_applicable', predicate='not_applicable', setting='zero_shot'),
                'Changed tokens or workload')
    gate = dict(spec, package=reference, complete=True)
    if derived:
        gate['previous'] = prior
    if pilot:
        gate['release'] = release
    return gate


def pilot_decision(package, decision_ref, *, receipts, replay):
    """Recompute the owner's decision and check additional non-negotiable minima."""
    decision = read_bound(decision_ref)
    evidence = read_bound(decision['evidence'])
    require(decision['package'] == stable_hash(package)
            and set(receipts) == {'diagnostics','controls_source','controls_judge'}
            and all(evidence[k] == receipts[k] for k in ('diagnostics','controls_judge')),
            'Foreign release evidence')
    stages = {k:read_bound(v) for k,v in receipts.items()}
    for k, stage in stages.items():
        require(stage['stage'] == k and stage['package'] == decision['package']
                and stage['receipt']['stage'] == k
                and stage['receipt']['accepted_by_owner'] is True
                and stage['receipt']['state'] == 'settled', 'Unaccepted stage')
    # Recheck linked, sealed outputs in the independent CPU adapter. A passed
    # flag is insufficient. Summaries below come from replay, not the flag.
    result, diag, controls, checks = replay(package, stages, evidence)
    require(stable_hash(result) == stable_hash(decision) and decision['passed'] is True
            and decision['checks'] and all(x is True for x in decision['checks'].values()),
            'Independent decision failed or changed')
    require(all(x['observed'] in ('entailment','neutral','contradiction')
                and type(x['causal_probe']) is bool for x in diag), 'Unknown diagnostic label')
    require(len(diag) == len({x['key'] for x in diag}) == 48
            and all(x['parseable'] is True for x in diag), 'Incomplete diagnostic outputs')
    scored = [x for x in diag if x['expected'] is not None]
    neutral = [x for x in scored if x['expected'] == 'neutral']
    require(len(scored) == 42 and len(neutral) == 20
            and sum(x['expected'] == x['observed'] for x in scored) >= 29
            and sum(x['observed'] == 'neutral' for x in neutral) >= 8
            and sum(x['causal_probe'] and x['observed'] == 'entailment' for x in diag) < 2,
            'Diagnostic acceptance failed')
    require(len({x['key'] for x in controls}) == 8
            and Counter(x['group'] for x in controls) == GROUPS
            and all(x['traceable'] is True for x in controls), 'Control correspondence failed')
    good = [x for x in controls if x['usable_pair'] is True]
    require(len(good) >= 6 and all(sum(x['group'] == g for x in good) >= 2 for g in GROUPS),
            'Insufficient paired controls')
    require(all(checks[k] is True for k in ('identity','masking','evidence','no_systematic_failure',
                                             'both_completeness_levels','no_truncation')),
            'Scientific safeguards failed')
    require(any(x['relation_retained'] is True for x in good),
            'Investigate universally zero relationship completeness')
    for key in ('source','judge'):
        cap = package['contracts']['pilot_' + key]['limits'][2]
        require(0 < decision['estimate'][key]['conservative'] <= cap, 'Insufficient capacity')
    return decision_ref


def headroom(summary, project, *, remaining_formal, formal_ready, seconds):
    """Protect unreserved formal commitments in addition to all live reservations."""
    require(formal_ready is False and not summary['blocked']
            and summary['open_allocations'] < project['max_concurrency']
            and summary['outstanding_gpu_seconds'] + integer(seconds, 'seconds', 1)
            <= project['maximum_outstanding_gpu_seconds']
            and summary['remaining_gpu_seconds'] >= seconds + integer(remaining_formal, 'formal'),
            'Formal priority, accounting or project limits prevent release')


def capacity(package_ref, stage, history, permission, now):
    """Check cumulative requested and actual costs, including failed attempts."""
    package = read_bound(package_ref)
    require(stage in REQUESTS and package_ref['sha256'] != SUPERSEDED
            and permission['package'] == package_ref
            and all(permission[k] is True for k in ('researcher','institution','resource_owner')),
            'Missing specific permission')
    seconds = package['contracts'][stage]['limits'][2]
    require(package['commit'] != OLD_COMMIT and seconds > 0
            and timestamp(permission['valid_from']) <= timestamp(now)
            and timestamp(now)+seconds <= min(timestamp(permission['valid_until']),
                                              timestamp(package['expiry_no_later_than'])),
            'Outside effective validity')
    seen = set()
    asked, used = [0,0], [0,0]
    for row in history:
        name = row['stage']
        require(name in REQUESTS and name not in seen and row['state'] == 'settled',
                'Open or repeated semantic allocation')
        seen.add(name)
        phase = int(name.startswith('pilot'))
        require(integer(row['actual'], 'actual') <= integer(row['requested'], 'requested', 1)
                <= package['contracts'][name]['limits'][2], 'Invalid accounting')
        asked[phase] += row['requested']
        used[phase] += row['actual']
    require(stage not in seen and len(seen) < 5, 'Attempt already used')
    asked[int(stage.startswith('pilot'))] += seconds
    require(all(used[i] <= asked[i] <= PHASES[i] for i in range(2)), 'Phase exhausted')
    return seconds


def settlement(ledger, snapshot, execution_id, *, now):
    """Use ResourceLedger for real settlement, including failed jobs. Never release by hand."""
    summary = ledger.reconcile(snapshot, now=now)
    require(not summary['blocked'], 'Accounting requires review')
    with ledger._locked():
        data = ledger._load()
        require(not data['blocked'], 'Accounting changed')
        return data['entries'][execution_id]


def owner_record(entry, manifest, terminal, gate_ref):
    """Match allocation-level sacct exit evidence and sealed raw output to the exact task."""
    plan, gate = read_bound(manifest), read_bound(gate_ref)
    task = read_bound(plan['manifests']['task'])
    approval = read_bound(plan['manifests']['approval'])
    workload = read_bound(task['resource_workload'])
    package = read_bound(gate['package'])
    job = entry['job_id']
    alloc = entry['accounting']
    key = plan['execution_id']
    stage = gate['stage']
    require(gate['package']['sha256'] != SUPERSEDED and package['commit'] != OLD_COMMIT
            and stage in REQUESTS and isinstance(job, str) and job.isdigit(), 'Wrong package or job')
    require(entry['state'] == 'settled' and entry['runtime_claimed'] is True
            and entry['execution_manifest_sha256'] == manifest['sha256']
            and entry['token'] == alloc['token'] == plan['reservation_id']
            and terminal == [job, 'COMPLETED', '0:0'] and job == alloc['job_id']
            and alloc['state'] == 'COMPLETED' and alloc['allocated_gpus'] == 1
            and alloc['restarts'] == 0 and entry['proposal']['execution_id'] == key
            and 0 < entry['actual_gpu_seconds'] == alloc['elapsed_seconds']
            <= entry['reserved_gpu_seconds'] == plan['resources']['walltime_seconds']
            <= package['contracts'][stage]['limits'][2], 'Missing terminal accounting')
    require(task['source_acceptance'] == approval['semantic_acceptance']
            == workload['semantic_acceptance'] == gate_ref and gate['complete'] is True
            and task['rows'] == gate['requests'] and task['stage'] == stage
            and task['version'] == package['binding'] and plan['repository_commit'] == package['commit'],
            'Unbound task release')
    receipt = verify_results(plan['output_dir'], plan['resource_identity'])
    records = receipt['results']
    require(receipt['resource_record_id'] == key and receipt['complete'] is True
            and not receipt['trailing_partial_line'] and [x['request_id'] for x in records]
            == [x['item_id'] for x in gate['items']], 'Unverified result population')
    raw = Path(plan['output_dir']) / 'predictions.PRIVATE.jsonl'
    with raw.open() as stream:
        require([json.loads(line) for line in stream] == records, 'Raw and sealed outputs differ')
    for item, rec in zip(gate['items'], records):
        require(rec['token_ids_sha256'] == item['input_sha256']
                and rec['resource_record_id'] == key and rec['execution'] == plan['resource_identity']
                and rec['execution_status'] == 'completed' and rec['status'] != 'missing_prediction', 'Result identity mismatch')
    result = dict(stage=stage, state='settled', job_id=job, actual=entry['actual_gpu_seconds'],
                  requested=entry['reserved_gpu_seconds'], accepted_by_owner=True, execution_id=key,
                  manifest=manifest, accounting=dict(state='COMPLETED',exit_code='0:0'))
    if stage.startswith('pilot'):
        result['release'] = gate['release']
    return result


def publish_once(path, value):
    """Idempotent under the existing event lock. Reject divergent replay."""
    path = Path(path)
    try:
        publish(path, value)
    except FileExistsError:
        require(stable_hash(json.loads(path.read_text())) == stable_hash(value),
                'Existing handoff differs')


def preflight(binding, gate_ref, *, now, remaining_formal, formal_ready, unresolved,
              release_pin, verify, replay, receipts):
    """Final read-only admission check under serial_event. Reservation is still mandatory."""
    from schema_study.execution.resource_project_amendment import effective_project
    from schema_study.execution.work_package_authority import validate_authority, validate_derived_attempt

    gate = read_bound(gate_ref)
    stage, reference = gate['stage'], gate['package']
    package = inspect_package(reference, verify=verify, **release_pin)
    require(stage in REQUESTS and set(receipts) == set(list(REQUESTS)[:list(REQUESTS).index(stage)]),
            'Previous accepted stages missing or out of order')
    for name, link in receipts.items():
        result = read_bound(link)
        require(result['stage'] == name and result['package'] == stable_hash(package)
                and result['receipt']['stage'] == name, 'Different stage output')
    validation = {k:v for k,v in receipts.items() if not k.startswith('pilot')}
    expected = stage_input(reference, stage, prior=receipts.get(stage.replace('judge','source')),
                           release=gate.get('release'), receipts=validation, replay=replay)
    require(expected == gate, 'Not the verified input gate')
    approval = binding.refs['approval']
    q = binding.proposal
    task = binding.task
    require(not unresolved and task['source_acceptance'] == approval['semantic_acceptance']
            == binding.workload['semantic_acceptance'] == gate_ref and gate['complete'] is True
            and binding.task_version == task['version'] == package['binding']
            and task['protocol'] == package['contracts'][stage] and task['stage'] == stage
            and task['rows'] == gate['requests'] and task['population_id'] == gate['population']
            and package['commit'] == binding.plan['repository_commit'] != OLD_COMMIT
            and approval['automatic_retry'] is False and approval['automatic_requeue'] is False
            and not q['retry_of'] and q['gpus'] == 1 and q['requests'] == len(gate['items']),
            'Unresolved intent or incompatible task')
    history, seen = [], set()
    require(binding.plan['resources']['gres'] == 'gpu:rtx_3090:1'
            and binding.plan['resources']['min_gpu_memory_mib'] >= 23000
            and binding.plan['mode'] in ('inference','inference_smoke')
            and binding.plan['synthetic'] is False and binding.plan['resources']['gpus'] == 1
            and binding.plan['limits']['max_requests'] == q['requests']
            and binding.plan['limits']['micro_batch_size'] == 1
            and binding.plan['limits']['max_new_tokens'] == package['contracts'][stage]['limits'][1], 'Wrong execution path')
    ledger = binding.ledger
    with ledger._locked():
        data = ledger._load()
        require(data['version'] == 'resource-ledger-v2.1', 'Canonical project required')
        grant = validate_authority(data, approval, now=now)
        require(grant and grant['maximum_workers'] == grant['maximum_attempts'] == 1
                and grant['institutional_permission'] is True, 'Dedicated permission required')
        permission = read_bound(grant['confirmation'])
        validate_derived_attempt(data, approval, binding.profile, binding.workload, q, now=now)
        for key, entry in data['entries'].items():
            phase = data['phases'][data['entry_phases'][key]]
            for unit in phase['workload']['units']:
                if unit['unit_id'] in entry['proposal']['unit_ids']:
                    seen.update(item['item_id'] for item in unit['items'] if 'item_id' in item)
            old = phase['approval'].get('semantic_acceptance')
            if old is None:
                continue
            prior = read_bound(old)
            if prior.get('package', {}).get('sha256') == reference['sha256']:
                parent = prior['stage']
                require(parent in receipts, 'Unresolved or repeated release')
                owner = read_bound(receipts[parent])['receipt']
                require(owner['accepted_by_owner'] is True and owner['execution_id'] == key
                        and owner['job_id'] == entry['job_id'] and entry['runtime_claimed'] is True
                        and entry['accounting']['state'] == 'COMPLETED'
                        and owner['manifest']['sha256'] == entry['execution_manifest_sha256']
                        and owner['actual'] == entry['actual_gpu_seconds']
                        and owner['requested'] == entry['reserved_gpu_seconds'],
                        'Ungrounded prior receipt')
                require(read_bound(owner['manifest'])['execution_id'] == key, 'Stale manifest')
                history.append(dict(stage=prior['stage'], state=entry['state'],
                                    requested=entry['reserved_gpu_seconds'],
                                    actual=entry.get('actual_gpu_seconds')))
        require({r['stage'] for r in history} == set(receipts), 'No matching ledger history')
        seconds = capacity(reference, stage, history, permission, now)
        headroom(ledger._summary(data), effective_project(data), remaining_formal=remaining_formal,
                 formal_ready=formal_ready, seconds=seconds)
    units = [u for u in binding.workload['units'] if u['unit_id'] in q['unit_ids']]
    require(len(units) == 1 and len(units[0]['items']) == len(gate['items'])
            and all(all(real[k] == v for k,v in item.items())
                    for real,item in zip(units[0]['items'], gate['items']))
            and not seen.intersection(x['item_id'] for x in gate['items'])
            and q['walltime_seconds'] == seconds, 'Duplicate inputs or changed work')
    return seconds


def next_event(history, receipts, *, unresolved=False):
    """One bounded action for the existing coordinator. Never run a polling loop."""
    names = [v['stage'] for v in history]
    require(len(set(names)) == len(names) and set(names) <= set(REQUESTS)
            and set(receipts) <= set(names), 'Unknown or duplicate semantic history')
    if unresolved:
        return 'inspect_submission', None
    if any(row['state'] != 'settled' for row in history):
        return 'await_settlement', None
    for row in history:
        if row['accounting']['state'] != 'COMPLETED':
            return 'hold_failure', row['stage']
        if row['stage'] not in receipts:
            return 'verify_receipt', row['stage']
    for name in REQUESTS:
        if name not in receipts:
            if name.endswith('judge'):
                parent = read_bound(receipts[name.replace('judge','source')])
                if parent['skip_empty']:
                    require(not read_bound(parent['next_requests']), 'Contradictory derivation')
                    return 'no_judgements', name
            return 'review_release' if name.startswith('pilot') else 'review_inputs', name
    return 'complete', None


def process_terminal(ledger, snapshot, manifest, terminal, gate_ref, *,
                     now, directory, process, previous=None):
    """Re-enter on an existing event. Keep accounting even if CPU acceptance fails.

    process is the verified, deterministic scientific CPU adapter. Its return
    is a bound stage reference. No output is accepted on scheduler status alone.
    """
    key = read_bound(manifest)['execution_id']
    entry = settlement(ledger, snapshot, key, now=now)
    if entry['state'] != 'settled':
        return 'await_settlement', None
    if entry['accounting']['state'] != 'COMPLETED':
        return 'hold_failure', None
    record = owner_record(entry, manifest, terminal, gate_ref)
    gate = read_bound(gate_ref)
    require(gate.get('previous') == previous, 'Wrong predecessor receipt')
    stage = record['stage']
    root = Path(directory) / gate['package']['sha256'] / stage
    publish_once(root / 'allocation.PRIVATE.json', record)
    result = process(record, previous, root)
    value = read_bound(result)
    require(value['stage'] == stage and value['receipt'] == record
            and value['package'] == stable_hash(read_bound(gate['package'])),
            'Unlinked scientific receipt')
    publish_once(root / 'accepted.PRIVATE.json', result)
    return 'processed', result
