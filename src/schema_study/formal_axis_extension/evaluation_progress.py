"""Read-only checks for a settled evaluation split or partition."""

from pathlib import Path

from schema_study.design.joint_contract import identity
from schema_study.preservation.checkpoint_retention import bound, digest, require
from schema_study.preservation.prediction_storage import incremental_snapshot, iter_incremental


def split_review(root, expected_ids, *, group, binding, checkpoint, condition_id,
                         split, config_hash, data_identity):
    """Return a disabled continuation inventory. Never score or submit a partial run."""
    require(group in ('A','B','C') and (group == 'A') == (checkpoint is None),
            'Missing or unexpected checkpoint')
    root = Path(root).resolve()
    expected = list(expected_ids)
    require(expected and len(set(expected)) == len(expected), 'Missing or duplicate population')
    completed, paused = root / 'completion.json', root / 'continuation.json'
    require(completed.is_file() != paused.is_file(), 'Ambiguous or absent receipt')
    complete = completed.is_file()
    receipt = completed if complete else paused
    checksum = digest(receipt)
    payload = bound(dict(path=str(receipt), sha256=checksum))
    status = 'execution_completed_pending_scientific_acceptance' if complete else 'paused_at_request_boundary'
    require(payload['status'] == status and payload['scientific_result_accepted'] is False
            and payload['binding'] == binding, 'Wrong split receipt')
    if complete:
        require(payload['output'] == str(root) and payload['configuration_sha256'] == config_hash
                and payload['data_identity'] == data_identity and payload['expected_examples'] == len(expected)
                and payload['expected_ids_sha256'] == identity(expected), 'Wrong completed population')
    snapshot = payload['prediction_snapshot']
    require(Path(snapshot['path']) == root / 'prediction_snapshot.json', 'Foreign snapshot')
    evidence = bound(snapshot)
    require(evidence['binding'] == identity([binding, str(checkpoint)])
            and evidence == incremental_snapshot(root), 'Changed prediction store')
    found = set()
    invalid = 0
    for row in iter_incremental(root):
        require(row['condition_id'] == condition_id and row['split'] == split
                and row['dataset'] == ('bc8' if split == 'bc8' else 'biored')
                and row['configuration_sha256'] == config_hash and row['data_identity'] == data_identity
                and row['example_id'] not in found, 'Duplicate or unrelated record')
        if row['status'] in ('valid_positive', 'valid_negative'):
            require(row['prediction'] is not None, 'Missing prediction')
        else:
            require(group in ('A','B') and row['prediction'] is None and row['status'] in
                    ('parse_failure','incomplete_output','invalid_label_or_shape'), 'Unresolved execution failure')
            invalid += 1
        if group in ('A','B'):
            require(isinstance(row['raw_output'], str) and isinstance(row['generated_token_ids'], list)
                    and row['finish_reason'] in ('eos','length') and row['input_sha256'],
                    'Missing generation evidence')
        found.add(row['example_id'])
    require(found <= set(expected), 'Unrelated predictions')
    prefix = found == set(expected[:len(found)])
    remaining = [x for x in expected if x not in found]
    require(complete == (not remaining), 'Receipt and counts disagree')
    require(digest(receipt) == checksum
            and evidence == bound(snapshot) and evidence['database_sha256'] == digest(root / 'predictions.sqlite'),
            'Evidence changed during review')
    state = 'ready_for_scoring' if complete else 'paused_at_request_boundary'
    return dict(state=state if prefix else 'noncontiguous_review_required', retained_invalid=invalid,
                condition_id=condition_id, split=split, processed=len(found), expected=len(expected),
                remaining=len(remaining), pending_ids=remaining, pending_ids_sha256=identity(remaining),
                population_sha256=identity(expected), resume=dict(root=str(root), manifest=snapshot),
                receipt=dict(path=str(receipt), sha256=checksum), executable=False,
                scientific_result_accepted=False)

def encoder_split_review(root, expected_ids, **kwargs):
    result = split_review(root, expected_ids, group='C', **kwargs)
    require(result['state'] != 'noncontiguous_review_required', 'Not a frozen prefix')
    result.pop('retained_invalid')
    return result


def review_spec(plan, spec, root, expected_ids):
    """Call with a ledger-verified manifest and the original partition ordering."""
    from schema_study.execution.experiment_governance import (
        canonical_condition, read_bound, verify_checkpoint_receipts)
    from schema_study.execution.resource_contract import digest as contract_hash
    from schema_study.extraction.joint_extraction import condition_identity
    from schema_study.execution.accepted_runtime import segment_rows
    require(spec in plan['formal_conditions'] and spec['mode'] == 'evaluate', 'Foreign split')
    co = canonical_condition(read_bound(spec['condition_ref']))
    cfg = read_bound(spec['config_ref'])
    require(co['condition_id'] == spec['condition_id'] and co['group'] == spec['group']
            and contract_hash(co) == spec['condition_sha256']
            and contract_hash(cfg) == spec['config_sha256']
            and spec['data_identity'] == plan['formal_binding']['dataset_sha256'], 'Scientific identity changed')
    verify_checkpoint_receipts(spec, co, cfg)
    ids = list(expected_ids)
    part = spec.get('partition')
    if part is not None:
        require(len(ids) == part['expected_records'] and identity(ids) == part['expected_ids_sha256'],
                'Foreign partition')
    if spec.get('segment'):
        ids = [r['example_id'] for r in segment_rows(
            ({'example_id': x} for x in ids), spec['segment'])]
    report = split_review(root, ids, group=co['group'], checkpoint=spec.get('checkpoint'),
                          binding=condition_identity(co, cfg, spec['data_identity']),
                          condition_id=co['condition_id'], split=spec['split'],
                          config_hash=spec['config_sha256'], data_identity=spec['data_identity'])
    require(all(r['execution_receipt']['execution_id'] == plan['execution_id']
                for r in iter_incremental(root)), 'Unbound prediction provenance')
    return report


def verified_union(expected, reviews):
    """Read immutable split segments, preserving raw records and original execution receipts."""
    expected = list(expected)
    require(expected and len(expected) == len(set(expected)), 'Repeated population')
    index = {}
    scope = None
    for report in reviews:
        require(report['state'] in ('ready_for_scoring','paused_at_request_boundary'), 'Review gap first')
        source = report['resume']
        receipt = bound(report['receipt'])
        require(receipt['prediction_snapshot'] == source['manifest'], 'Different snapshot')
        inventory = bound(source['manifest'])
        require(inventory == incremental_snapshot(source['root']), 'Changed predictions')
        key = (report['condition_id'], report['split'], inventory['binding'])
        require(scope is None or scope == key, 'Mixed execution binding')
        scope = key
        for row in iter_incremental(source['root']):
            rid = row['example_id']
            require(rid not in index, 'Duplicate record across segments')
            index[rid] = row
    require(set(expected) == set(index), 'Incomplete or unrelated prediction union')
    return [index[k] for k in expected]
