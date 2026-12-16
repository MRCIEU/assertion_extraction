"""Verify one checkpoint-bound successor of a normally completed partial allocation.

This is an eligibility check inside ResourceLedger's existing locked reservation;
it neither writes accounting nor submits jobs. Historical COMPLETED stays intact.
"""
from pathlib import Path
import math
from schema_study.execution.resource_contract import require, digest
from schema_study.execution.experiment_governance import read_bound, file_hash


def validate(data, approval, proposal, predecessor):
    proof_ref = proposal.get('planned_continuation')
    require(proof_ref and proof_ref == approval.get('planned_continuation'), 'Continuation requires exact phase approval')
    proof = read_bound(proof_ref)
    require(proof.get('version') == 'accepted-partial-training-continuation/1' and proof.get('predecessor_execution_id') == predecessor,
            'Wrong continuation predecessor')
    require(proposal.get('retry_of') == [], 'Planned continuation is not a failed-attempt retry')
    entry = data['entries'][predecessor]
    require(entry['state'] == 'settled' and entry.get('accounting', {}).get('state') == 'COMPLETED',
            'Normal partial allocation must first be terminal and settled')
    old_ref = proof['predecessor_manifest']; old = read_bound(old_ref)
    require(old_ref['sha256'] == entry.get('execution_manifest_sha256') and old['execution_id'] == predecessor,
            'Predecessor execution manifest differs')
    old_specs = old['formal_conditions']; specs = approval['formal_conditions']
    require(len(old_specs) == len(specs) == 1 and specs[0]['mode'] == old_specs[0]['mode'] == 'train',
            'One training trajectory required')
    previous, current = old_specs[0], specs[0]
    ignored = {'resume', 'resume_checkpoint_ref', 'stop_after_step'}
    require({k:v for k,v in previous.items() if k not in ignored} == {k:v for k,v in current.items() if k not in ignored},
            'Continuation changed scientific training configuration')
    root = Path(old['output_dir']) / digest([previous['condition_id'], 'train', previous.get('split'), previous.get('partition')])
    require(Path(proof['partial_receipt']['path']) == root/'continuation.json' and not (root/'completion.json').exists(),
            'Missing partial trajectory or scientific task already complete')
    partial = read_bound(proof['partial_receipt'])
    require(partial.get('formal_training_complete') is False and partial['status'] in ('paused_at_optimizer_checkpoint','paused_at_epoch_checkpoint'),
            'Predecessor is not an accepted partial trajectory')
    cp = Path(partial['resume_checkpoint']).resolve()
    require(root.resolve() in cp.parents and str(cp) == current['resume'] and
            current['resume_checkpoint_ref'] == proof['checkpoint_inventory'] and
            Path(proof['checkpoint_inventory']['path']) == cp/'files.json', 'Checkpoint provenance differs')
    read_bound(proof['checkpoint_inventory'])
    from schema_study.preservation.checkpoint_retention import inspect
    checked = inspect(cp, binding=partial['binding']); header = checked['header']
    from schema_study.extraction.joint_extraction import checkpoint_training_binding
    condition=read_bound(current['condition_ref']);configuration=read_bound(current['config_ref'])
    from schema_study.execution.experiment_governance import canonical_condition
    expected=checkpoint_training_binding(canonical_condition(condition),configuration,current['data_identity'])
    require(header['binding']==expected,'Checkpoint scientific identity differs')
    n=proof['training_candidates'];s=configuration['scientific'];batch=s['effective_batch_size'];epochs=s['epochs']
    require(type(n) is int and n>0 and proof['original_total_presentations']==n*epochs,'Training population bound differs')
    phase=data['phases'][data['entry_phases'][predecessor]]
    units=[u for u in phase['workload']['units'] if u['unit_id'] in entry['proposal']['unit_ids']]
    require(len(units)==1 and units[0]['training_examples']==n*epochs,'Original workload presentation count differs')
    total=math.ceil(n/batch)*epochs;epoch,cursor,step=header['epoch'],header['cursor'],header['step']
    require(type(epoch) is type(cursor) is type(step) is int and 0<=epoch<epochs and 0<=cursor<=n and
            (cursor==n or cursor%batch==0),'Invalid accepted presentation cursor')
    require(step==epoch*math.ceil(n/batch)+math.ceil(cursor/batch) and 0<step<total and
            step==partial['completed_steps']==proof['completed_steps'] and
            total==header['total_steps']==partial['total_steps']==current['stop_after_step'], 'Checkpoint update/scheduler boundary differs')
    require(proof['epoch']==epoch and proof['cursor']==cursor and proof['order_hash']==header['order_hash'] and
            proof['remaining_steps']==total-step and proof['remaining_presentations']==n*epochs-(epoch*n+cursor),
            'Remaining training population differs')
    for key, other in data['entries'].items():
        if key==predecessor or other['state']=='released':continue
        ref=other['proposal'].get('planned_continuation')
        if ref:
            require(read_bound(ref)['predecessor_execution_id']!=predecessor,'Duplicate continuation of the same accepted boundary')
    return proof


def validate_chain(data, approval, proposal, collisions):
    """Require one unforked history, including *every* prior scientific collision.

    The tip is checked against the live checkpoint. Earlier immutable receipts
    remain required after their weights have been retired under retention policy.
    """
    pending = set(collisions)
    tip = read_bound(proposal['planned_continuation'])['predecessor_execution_id']
    require(tip in pending, 'Missing accepted predecessor')
    proof = validate(data, approval, proposal, tip)
    while True:
        require(tip in pending, 'Unknown or repeated predecessor')
        pending.remove(tip)
        entry = data['entries'][tip]
        require(entry['state'] == 'settled' and entry['accounting']['state'] == 'COMPLETED',
                'Unsettled historical boundary')
        manifest = read_bound(proof['predecessor_manifest'])
        require(entry['execution_manifest_sha256'] == proof['predecessor_manifest']['sha256']
                and manifest['execution_id'] == tip, 'Historical binding changed')
        ref = entry['proposal'].get('planned_continuation')
        require(ref == manifest.get('planned_continuation'), 'Historical proof mismatch')
        if not ref:
            break
        phase = data['phases'][data['entry_phases'][tip]]['approval']
        require(ref == phase.get('planned_continuation'), 'Historical approval mismatch')
        earlier = read_bound(ref)
        prior = read_bound(earlier['partial_receipt'])
        require(earlier['version'] == 'accepted-partial-training-continuation/1'
                and 0 < prior['completed_steps'] == earlier['completed_steps'] < proof['completed_steps']
                and earlier['original_total_presentations'] == proof['original_total_presentations']
                and earlier['checkpoint_inventory'] == manifest['formal_conditions'][0]['resume_checkpoint_ref'],
                'Broken prior training boundary')
        tip, proof = earlier['predecessor_execution_id'], earlier
    require(not pending, 'Extraneous or forked training history')
