"""Read-only checks for a settled, sequential encoder evaluation split."""

from pathlib import Path

from schema_study.design.joint_contract import identity
from schema_study.preservation.checkpoint_retention import bound, digest, require
from schema_study.preservation.prediction_storage import incremental_snapshot, iter_incremental


def encoder_split_review(root, expected_ids, *, binding, checkpoint, condition_id,
                         split, config_hash, data_identity):
    """Return a disabled continuation inventory. Never score or submit a partial run."""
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
    for row in iter_incremental(root):
        require(row['condition_id'] == condition_id and row['split'] == split
                and row['dataset'] == ('bc8' if split == 'bc8' else 'biored')
                and row['configuration_sha256'] == config_hash and row['data_identity'] == data_identity
                and row['example_id'] not in found, 'Duplicate or unrelated record')
        require(row['status'] in ('valid_positive', 'valid_negative') and row['prediction'] is not None,
                'Unresolved encoder prediction')
        found.add(row['example_id'])
    require(found == set(expected[:len(found)]), 'Stored records are not a frozen prefix')
    remaining = expected[len(found):]
    require(complete == (not remaining), 'Receipt and counts disagree')
    require(digest(receipt) == checksum
            and evidence == bound(snapshot) and evidence['database_sha256'] == digest(root / 'predictions.sqlite'),
            'Evidence changed during review')
    return dict(state='ready_for_scoring' if complete else 'paused_at_request_boundary',
                condition_id=condition_id, split=split, processed=len(found), expected=len(expected),
                remaining=len(remaining), pending_ids=remaining, pending_ids_sha256=identity(remaining),
                population_sha256=identity(expected), resume=dict(root=str(root), manifest=snapshot),
                receipt=dict(path=str(receipt), sha256=checksum), executable=False,
                scientific_result_accepted=False)
