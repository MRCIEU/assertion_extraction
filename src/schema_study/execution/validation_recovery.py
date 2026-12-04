"""Narrow failed checkpoint-comparison recovery under the existing delegated grant."""
import copy
from pathlib import Path
from schema_study.execution.resource_contract import require, digest
from schema_study.execution.runtime_binding import read_bound
from schema_study.execution.resource_workload import compile_formal_units


def reduced_profile_permitted(data, approval, profile, grant):
    if digest(profile) in grant['permitted_profile_sha256']:
        return True
    for phase in data['phases'].values():
        old = phase['profile']
        if phase['approval'].get('delegated_work_package') != approval.get('delegated_work_package') or digest(old) not in grant['permitted_profile_sha256']:
            continue
        expected = copy.deepcopy(old)
        for mode, variants in expected['compatible_resources_by_mode'].items():
            for name, resource in variants.items():
                new = profile.get('compatible_resources_by_mode', {}).get(mode, {}).get(name, {})
                wall = new.get('walltime_seconds', 0)
                require(type(wall) is int and 0 < wall <= resource['walltime_seconds'], 'Only a shorter original resource allocation is permitted')
                resource['walltime_seconds'] = wall
        if expected == profile:
            return True
    return False


def recovery_workload(original, identity):
    """Only the previously failed E5 step-three pair; no accepted forwards repeat."""
    require(len(original['units']) == 3, 'Original encoder workload missing')
    unit = original['units'][2]
    reference = [x for x in unit['items'] if x['role'] == 'training' and x['stage'] == 'reference']
    resumed = [x for x in unit['items'] if x['role'] == 'training' and x['stage'] == 'resume']
    require(len(reference) == 48 and len(resumed) == 16, 'Original step schedule differs')
    items = reference[32:] + resumed
    require([x['example_id'] for x in reference[32:]] == [x['example_id'] for x in resumed], 'Original resume inputs differ')
    descriptor = {'unit_id': unit['unit_id']+'-resume-recovery', 'kind': 'training', 'identity': identity,
        'formal_group': 'C', 'task_version': 'formal-three-groups/2.0.0', 'target_kind': 'classification_heads',
        'readiness_workload': 'WP-F0C', 'training_steps': 2, 'checkpoint_boundary': True, 'depends_on': [],
        'items': [{k:x[k] for k in ('item_id','condition','role','stage')} for x in items]}
    return compile_formal_units([descriptor], items)['workload']


def validate_encoder_recovery(recovery, *, data=None, approval=None, workload=None, proposal=None):
    require(recovery.get('kind') == 'encoder-step-three-checkpoint-recovery-v1', 'Unknown recovery scope')
    original = read_bound(recovery['original_manifest'])
    refs = {k:read_bound(v) for k,v in original['readiness_refs'].items()}
    require(original['role'] == 'C-combined' and original['panel_sha256'] == digest(refs['panel']), 'Original panel binding differs')
    comparison_path = Path(original['output_dir'])/'resume_comparison.PRIVATE.json'
    require(Path(recovery['comparison']['path']) == comparison_path, 'Unrelated failure evidence')
    comparison = read_bound(recovery['comparison'])
    require(comparison['accepted'] is False and comparison['exact']['optimizer_sha256'] is False, 'No failed optimizer comparison')
    checkpoint = Path(original['output_dir'])/'case-02-reference/checkpoints/step-00000002'
    require(recovery['checkpoint_directory'] == str(checkpoint), 'Wrong original checkpoint')
    require(set(recovery['checkpoint_files']) == {'files.json','header.json','model.pt','training_state.pt'}, 'Incomplete checkpoint binding')
    from schema_study.execution.bp1_execution import digest as file_hash
    inventory=read_bound(recovery['checkpoint_files']['files.json'])
    require(set(inventory)=={'header.json','model.pt','training_state.pt'},'Original inventory differs')
    for name, ref in recovery['checkpoint_files'].items():
        require(ref['path']==str(checkpoint/name),'Wrong checkpoint path')
        if name!='files.json':require(ref['sha256']==inventory[name],'Checkpoint digest differs from frozen inventory')
    # Full model/state file verification runs on the allocated worker before loading.
    header = read_bound(recovery['checkpoint_files']['header.json'])
    require(header['step'] == 2 and header['cursor'] == 32, 'Wrong original checkpoint boundary')
    if proposal is not None:
        require(proposal['retry_of'] == [original['execution_id']], 'Recovery must bind its original failed execution')
        require(workload == recovery_workload(refs['workload'], proposal['identity']), 'Recovery changed frozen presentations or counters')
    if data is not None:
        old = data['entries'][original['execution_id']]
        require(old['state'] == 'settled' and old['accounting']['state'] == 'COMPLETED', 'Original allocation must be terminally accounted')
        require(old['execution_manifest_sha256'] == recovery['original_manifest']['sha256'], 'Original manifest is not canonical')
        old_approval = data['phases'][data['entry_phases'][original['execution_id']]]['approval']
        require(old_approval['delegated_work_package'] == approval['delegated_work_package'], 'Cannot change delegated authority')
        require(not any(u in data['receipts'] for u in [refs['workload']['units'][2]['unit_id']]), 'Accepted checkpoint unit must not be rerun')
    return original, refs
