"""New-checkpoint publication and conservative retention preparation.

Production retirement requires a separate exact approved transaction and fresh
replacement/readback evidence; policy approval alone cannot retire files. All
cooperating publishers/readers use the established POSIX record-lock protocol.
Existing checkpoints are never migrated or rewritten by this module.
"""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import uuid

from schema_study.execution.ledger_lock import ledger_lock

VERSION = 'checkpoint-retention-preparation-v1'


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    with os.fdopen(fd, 'w') as stream:
        json.dump(value, stream, sort_keys=True, indent=2)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    os.replace(name, path)
    sync_dir(path.parent)


def lock_path(root):
    return Path(root) / '.checkpoint-publication.lock'


def inspect(path, binding=None):
    """Check bytes and COMPLETE; this is not neural restoration acceptance."""
    path = Path(path)
    require(not path.is_symlink() and path.is_dir(), 'Unsafe/missing checkpoint')
    files = read(path / 'files.json')
    require(files and (path / 'COMPLETE').read_text().strip() == digest(path / 'files.json'), 'Missing/corrupt COMPLETE receipt')
    actual = set()
    for p in path.rglob('*'):
        require(not p.is_symlink(), 'Checkpoint links forbidden')
        if p.is_file():
            actual.add(str(p.relative_to(path)))
    require(actual == set(files) | {'files.json', 'COMPLETE'}, 'Unmanifested/missing checkpoint member')
    for name, checksum in files.items():
        p = path / name
        require(not Path(name).is_absolute() and p.resolve().is_relative_to(path.resolve()), 'Unsafe checkpoint member')
        require(p.is_file() and digest(p) == checksum, 'Checkpoint checksum mismatch')
    header = read(path / 'header.json')
    require(header.get('retention_protocol') == VERSION, 'Historical checkpoint is outside this retention protocol')
    require(header.get('resume_boundary') == 'completed_optimizer_step', 'Incomplete optimiser boundary')
    require(header.get('step', -1) >= 0 and header.get('cursor', -1) >= 0 and header.get('epoch', -1) >= 0, 'Missing progress identity')
    require('training_state.pt' in files, 'Missing optimiser/scheduler/RNG state')
    require('model.pt' in files or {'adapter/adapter_model.safetensors', 'adapter/adapter_config.json'} <= set(files), 'Missing model/adapter')
    if binding is not None:
        require(header['binding'] == binding, 'Condition identity mismatch')
    return {'path': str(path.resolve()), 'step': header['step'], 'header': header,
            'files': files, 'files_sha256': digest(path / 'files.json'),
            'bytes': sum((path / n).stat().st_size for n in actual)}


def publish(root, header, writer, *, synthetic=False):
    """writer writes model/adapter and complete training_state.pt into pending.

    A new protocol marker is added only before initial publication. No existing
    accepted identity is changed. No rolling cleanup is automatically invoked.
    """
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    require(not root.is_symlink(), 'Unsafe checkpoint root')
    with ledger_lock(lock_path(root)):
        scope = root / '.retention-scope.json'
        expected = {'version': VERSION, 'binding': header['binding'], 'synthetic': synthetic, 'historical_assets': False}
        if scope.exists():
            require(read(scope) == expected, 'Checkpoint scope changed')
        else:
            require(not list(root.glob('step-*')), 'Cannot adopt historical checkpoint directories')
            atomic(scope, expected)
        destination = root / ('step-%08d' % header['step'])
        require(not destination.exists(), 'Duplicate checkpoint publication')
        require(not (root / 'retirement_receipts' / (destination.name + '.json')).exists(), 'Retired identity cannot be republished')
        if (root / 'last.json').exists():
            require(header['step'] > read(root / 'last.json')['header']['step'], 'Publication regresses the historical latest step')
        accepted = [inspect(p, header['binding']) for p in root.glob('step-*')]
        require(not accepted or header['step'] > max(x['step'] for x in accepted), 'Regressing checkpoint step')
        pending = root / ('.pending-' + uuid.uuid4().hex); pending.mkdir()
        writer(pending)
        atomic(pending / 'header.json', {**header, 'retention_protocol': VERSION, 'synthetic': synthetic})
        members = {}
        for p in sorted(pending.rglob('*')):
            require(not p.is_symlink(), 'Publication link forbidden')
            if p.is_file():
                with p.open('rb') as stream:
                    os.fsync(stream.fileno())
                members[str(p.relative_to(pending))] = digest(p)
        atomic(pending / 'files.json', members)
        with (pending / 'COMPLETE').open('x') as stream:
            stream.write(digest(pending / 'files.json') + '\n'); stream.flush(); os.fsync(stream.fileno())
        sync_dir(pending); inspect(pending, header['binding'])
        os.rename(pending, destination); sync_dir(root)
        atomic(root / 'last.json', {'path': str(destination), 'header': read(destination / 'header.json')})
        return destination


@contextmanager
def checkpoint_reader(path, binding=None, timeout=30):
    """Hold the permanent lock through every read/restore of checkpoint bytes."""
    path = Path(path)
    with ledger_lock(lock_path(path.parent), timeout=timeout):
        receipt = inspect(path, binding)
        yield receipt


def bound(reference):
    require(isinstance(reference, dict) and Path(reference['path']).is_absolute(), 'Bound receipt required')
    require(digest(reference['path']) == reference['sha256'], 'Referenced receipt changed')
    return read(reference['path'])


def inspect_final(path, binding=None):
    """A selected inference artifact is distinct from a resumable checkpoint."""
    path = Path(path)
    require(not path.is_symlink(), 'Unsafe final artifact')
    manifest = read(path / 'FINAL_MODEL.json')
    require(manifest.get('version') == VERSION and manifest.get('purpose') == 'accepted_final_model', 'Not a final-model export')
    require((path / 'COMPLETE').read_text().strip() == digest(path / 'FINAL_MODEL.json'), 'Final export incomplete')
    require(binding is None or manifest['binding'] == binding, 'Final condition differs')
    actual = set()
    for p in path.rglob('*'):
        require(not p.is_symlink(), 'Final export links forbidden')
        if p.is_file(): actual.add(str(p.relative_to(path)))
    require(actual == set(manifest['files']) | {'FINAL_MODEL.json', 'COMPLETE'}, 'Final inventory differs')
    for name, value in manifest['files'].items():
        p = path / name
        require(not Path(name).is_absolute() and p.resolve().is_relative_to(path.resolve()), 'Unsafe final member')
        require(digest(p) == value, 'Final model changed')
    require('training_state.pt' not in manifest['files'], 'Final export unnecessarily includes optimiser')
    return manifest


def export_final(checkpoint, destination, evidence_refs):
    """Prepare a separate immutable inference export; never retire its source.

    The caller must later supply independent fresh-process acceptance. Generic
    tests use tiny fixtures; this work package invokes no real export.
    """
    checkpoint, destination = Path(checkpoint), Path(destination)
    require(not destination.resolve().is_relative_to(checkpoint.parent.resolve()), 'Permanent final must be outside rolling root')
    require(not destination.exists(), 'Refuse to replace final artifact')
    evidence = [bound(ref) for ref in evidence_refs]
    require(evidence, 'Selection/configuration evidence required')
    with checkpoint_reader(checkpoint) as receipt:
        destination.parent.mkdir(parents=True, exist_ok=True)
        pending = destination.parent / ('.pending-final-' + uuid.uuid4().hex); pending.mkdir()
        selected = [n for n in receipt['files'] if n == 'model.pt' or n.startswith('adapter/')]
        require(selected, 'No model tensors to export')
        for name in selected:
            target = pending / name; target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(checkpoint / name, target)
            with target.open('rb') as stream: os.fsync(stream.fileno())
        manifest = {'version': VERSION, 'purpose': 'accepted_final_model', 'binding': receipt['header']['binding'],
                    'synthetic': receipt['header']['synthetic'],
                    'source_checkpoint': receipt['path'], 'source_files_sha256': receipt['files_sha256'],
                    'source_header': receipt['header'], 'source_files': receipt['files'],
                    'selection_evidence': evidence_refs, 'files': {n: digest(pending / n) for n in selected},
                    'resumable': False, 'neural_readback_accepted': False}
        require(all(manifest['files'][n] == receipt['files'][n] for n in selected), 'Export differs from selected weights')
        atomic(pending / 'FINAL_MODEL.json', manifest)
        with (pending / 'COMPLETE').open('x') as stream:
            stream.write(digest(pending / 'FINAL_MODEL.json') + '\n'); stream.flush(); os.fsync(stream.fileno())
        sync_dir(pending); inspect_final(pending, manifest['binding'])
        os.rename(pending, destination); sync_dir(destination.parent)
        return destination


def _plan(root, dependency_ref, readback_refs):
    scope = read(root / '.retention-scope.json')
    require(scope['version'] == VERSION and scope['historical_assets'] is False, 'Historical cleanup forbidden')
    dependencies = bound(dependency_ref)
    require(dependencies.get('binding') == scope['binding'], 'Dependency condition differs')
    require(dependencies.get('complete') is True and dependencies.get('all_consumers_use_publication_lock') is True, 'Unresolved dependency/reader inventory')
    for ref in dependencies.get('source_refs', []):
        bound(ref)
    accepted = sorted((inspect(p, scope['binding']) for p in root.glob('step-*')), key=lambda x: x['step'])
    require(len({x['step'] for x in accepted}) == len(accepted), 'Duplicate step')
    by_path = {x['path']: x for x in accepted}
    final_acceptance = dependencies.get('completed_final_acceptance')
    terminal = False
    if final_acceptance:
        proof = bound(final_acceptance)
        require(proof.get('binding') == scope['binding'] and proof.get('synthetic') is scope['synthetic'], 'Final acceptance identity differs')
        require(proof.get('status') == 'PASSED' and proof.get('fresh_process') is True
                and proof.get('all_training_and_selection_complete') is True
                and proof.get('metrics_and_selection_evidence_preserved') is True, 'Final readback/selection not accepted')
        final_ref = proof['final_manifest_ref']; final_doc = bound(final_ref)
        final_dir = Path(final_ref['path']).parent
        require(not final_dir.resolve().is_relative_to(root.resolve()), 'Final artifact lies inside retirement root')
        require(inspect_final(final_dir, scope['binding']) == final_doc, 'Final export receipt differs')
        require(not any(dependencies.get(k) for k in ['active', 'pending_restoration', 'unresolved_acceptance']), 'Completed condition still has outstanding dependencies')
        for ref in final_doc['selection_evidence']: bound(ref)
        terminal = True
    protected = {} if terminal else {x['path']: ['latest_or_previous'] for x in accepted[-2:]}
    for role in ['active', 'pending_restoration', 'unresolved_acceptance', 'best_dev', 'final']:
        for value in dependencies.get(role, []):
            p = str(Path(value).resolve())
            require(p in by_path, 'Referenced checkpoint unavailable')
            protected.setdefault(p, []).append(role)
    # Selection/final records made by the existing training code are additional
    # protections, independent of caller-provided dependency lists.
    for name, field, role in [('best.json', 'checkpoint', 'best_dev'), ('completion.json', 'selected_checkpoint', 'final')]:
        source = root.parent / name
        if source.exists():
            value = read(source); p = str(Path(value[field]).resolve())
            if not terminal:
                require(p in by_path, 'Selection/final checkpoint unavailable')
                protected.setdefault(p, []).append(role)
            else:
                require(p == final_doc['source_checkpoint'], 'Accepted final does not preserve selected best model')
    readbacks = {}
    for ref in readback_refs:
        proof = bound(ref)
        require(proof.get('binding') == scope['binding'], 'Readback condition differs')
        require(proof.get('status') == 'PASSED' and proof.get('fresh_process') is True, 'Fresh-process restoration not accepted')
        required = ['weights', 'optimizer', 'scheduler', 'rng', 'global_step', 'data_cursor']
        require(all(proof.get('checks', {}).get(k) is True for k in required), 'Incomplete restoration validation')
        require(proof.get('synthetic') is scope['synthetic'], 'Synthetic/production evidence mismatch')
        p = str(Path(proof['checkpoint']).resolve())
        require(p in by_path and proof['files_sha256'] == by_path[p]['files_sha256'], 'Readback inventory changed')
        readbacks[p] = ref
    # Both recovery points must have passed readback, not merely file hashes.
    recovery_ready = terminal or (len(accepted) >= 2 and all(x['path'] in readbacks for x in accepted[-2:]))
    eligible = [x for x in accepted if x['path'] not in protected] if recovery_ready else []
    plan = {'version': VERSION, 'root': str(root.resolve()), 'binding': scope['binding'],
            'dependency_ref': dependency_ref, 'readback_refs': readback_refs,
            'protected': protected, 'eligible': eligible,
            'unpublished_pending': [str(p) for p in root.glob('.pending-*')],
            'blocked_reason': None if recovery_ready else 'Two complete fresh-process-validated recovery points required',
            'completed_final_independently_accepted': terminal,
            'production_cleanup_authorised': False, 'preserve_logs_metrics_and_receipts': True}
    return {**plan, 'plan_sha256': identity(plan)}


def retirement_plan(root, dependency_ref, readback_refs):
    root = Path(root)
    with ledger_lock(lock_path(root)):
        return _plan(root, dependency_ref, readback_refs)


def retire_synthetic(plan, checkpoint, operation_id, *, interrupt_after_rename=False):
    """Exercise the proposed transaction on small synthetic temp fixtures only.

    Production integration/activation requires the researcher's later policy
    approval and accepted restoration evidence. There is deliberately no flag
    that enables real cleanup through this test API.
    """
    root = Path(plan['root']).resolve()
    require(root.is_relative_to(Path(tempfile.gettempdir()).resolve()), 'Synthetic retirement must stay in OS temporary directory')
    require(read(root / '.retention-scope.json')['synthetic'] is True, 'Real checkpoint deletion is not implemented/authorised')
    return _retire_transaction(plan, checkpoint, operation_id, interrupt_after_rename=interrupt_after_rename, synthetic=True)


def retire_approved(plan, checkpoint, authorisation_ref, *, now=None):
    """Retire only an exact future formal transaction; never a historical sweep."""
    from datetime import datetime, timezone
    grant=bound(authorisation_ref);root=Path(plan['root']).resolve()
    now=now or datetime.now(timezone.utc)
    require(grant.get('state')=='approved' and grant.get('purpose')=='formal_new_checkpoint_retirement', 'Exact retirement authority required')
    require(grant.get('root')==str(root) and grant.get('binding')==plan['binding'] and grant.get('plan_sha256')==plan['plan_sha256'], 'Retirement authority differs')
    require(str(Path(checkpoint).resolve()) in grant.get('checkpoints',[]), 'Checkpoint not approved for retirement')
    require(datetime.fromisoformat(grant['valid_from'])<=now<datetime.fromisoformat(grant['valid_until']), 'Retirement authority expired')
    policy=bound(grant['policy_ref'])
    require(policy.get('implementation_and_preparation_accepted') is True and policy.get('historical_cleanup_authorised') is False, 'Accepted new-output policy required')
    require(read(root/'.retention-scope.json')['synthetic'] is False, 'Synthetic root cannot use production authority')
    return _retire_transaction(plan,checkpoint,grant['operation_id'],synthetic=False,authorisation_ref=authorisation_ref)


def _retire_transaction(plan, checkpoint, operation_id, *, interrupt_after_rename=False, synthetic, authorisation_ref=None):
    root=Path(plan['root']).resolve()
    checkpoint = Path(checkpoint).resolve()
    require(checkpoint.parent == root and checkpoint.name.startswith('step-'), 'Unsafe retirement target')
    require(operation_id and all(c.isalnum() or c in '-_' for c in operation_id), 'Unsafe operation ID')
    with ledger_lock(lock_path(root)):
        if authorisation_ref is not None:bound(authorisation_ref)
        journal = root / 'retirement_receipts' / (checkpoint.name + '.json')
        quarantine = root / ('.retiring-' + checkpoint.name)
        if journal.exists():
            receipt = read(journal)
            require(receipt['operation_id'] == operation_id, 'Duplicate cleanup under another operation')
            if receipt['state'] == 'RETIRED':
                return receipt
            bound(plan['dependency_ref'])
            for ref in plan['readback_refs']: bound(ref)
            for name, field in [('best.json', 'checkpoint'), ('completion.json', 'selected_checkpoint')]:
                source = root.parent / name
                require(not source.exists() or Path(read(source)[field]).resolve() != checkpoint
                        or plan.get('completed_final_independently_accepted'), 'New selection reference protects interrupted retirement')
        else:
            current = _plan(root, plan['dependency_ref'], plan['readback_refs'])
            require(current['plan_sha256'] == plan['plan_sha256'], 'Stale cleanup plan')
            item = next((x for x in current['eligible'] if x['path'] == str(checkpoint)), None)
            require(item is not None, 'Protected or unvalidated checkpoint')
            receipt = {'version': VERSION, 'operation_id': operation_id, 'state': 'INTENT',
                       'checkpoint_identity': item, 'plan_sha256': plan['plan_sha256'],
                       'synthetic': synthetic, 'authorisation_ref':authorisation_ref, 'weights_available': True}
            atomic(journal, receipt)
        if checkpoint.exists():
            require(not quarantine.exists(), 'Conflicting quarantine')
            os.rename(checkpoint, quarantine); sync_dir(root)
        if interrupt_after_rename:
            raise InterruptedError('Synthetic retirement interrupted after atomic rename')
        if quarantine.exists():
            require(not quarantine.is_symlink(), 'Unsafe quarantine')
            shutil.rmtree(quarantine)
        receipt.update(state='RETIRED', weights_available=False, retained_provenance=True)
        atomic(journal, receipt); sync_dir(root)
        return receipt


def refresh_bound_retention(root):
    """Refresh rolling protections after publication; never infer restore acceptance.

    An exact policy/dependency/readback binding can be supplied by the approved
    allocation. Missing or pending readbacks block retirement, not publication.
    Historical roots without this new binding retain their original behaviour.
    """
    root=Path(root);binding=root/'FORMAL_RETENTION_BINDING.json'
    if not binding.exists():return None
    contract=read(binding);policy=bound(contract['policy_ref'])
    required={'rolling latest/previous/best checkpoints','separate accepted final-model exports',
              'lossless incremental prediction packing','failure retention','protected scientific artifacts'}
    require(required<=set(policy.get('approved_policy',[])) and policy.get('implementation_and_preparation_accepted') is True,'Accepted retention policy required')
    plan=retirement_plan(root,contract['dependency_ref'],contract.get('readback_refs',[]))
    atomic(root/'RETENTION_PLAN.json',plan)
    # This planner cannot issue a retirement authorisation or new readback proof.
    return plan
