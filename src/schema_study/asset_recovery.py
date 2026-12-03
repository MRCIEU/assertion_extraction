#!/usr/bin/env python3
"""Selective recovery from an explicitly normalised archive index. Dry-run by default."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile



class RecoveryError(ValueError):
    pass


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def relative(value):
    if not isinstance(value, str) or not value or '\\' in value or ':' in value:
        raise RecoveryError('Invalid relative path')
    if any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise RecoveryError('Control character in path')
    parts = value.split('/')
    if any(p in {'', '.', '..'} for p in parts) or PurePosixPath(value).is_absolute():
        raise RecoveryError('Non-canonical or traversing path: ' + value)
    return value


def digest_value(value, optional=False):
    if value is None and optional:
        return None
    if not isinstance(value, str) or not re.fullmatch('[0-9a-f]{64}', value):
        raise RecoveryError('Missing or invalid SHA-256')
    return value


def no_symlinks(path):
    path = Path(os.path.abspath(path))
    for part in [path, *path.parents]:
        if part.is_symlink():
            raise RecoveryError('Symlink in filesystem path: ' + str(part))
    return path


def inside(path, root):
    return path == root or root in path.parents


def destination_root(path, backup, protected_roots=()):
    root = no_symlinks(path)
    if not Path(path).is_absolute():
        raise RecoveryError('Destination must be absolute')
    if any(inside(root, p) or inside(p, root) for p in [backup, Path(__file__).resolve().parents[2], *(no_symlinks(p) for p in protected_roots)]):
        raise RecoveryError('Destination overlaps backup or historical storage')
    return root


def read_json(path):
    with open(path, encoding='utf-8') as handle:
        return json.load(handle)


def validate_metadata(index, ledger):
    if index.get('schema_version') != 'stage2a.archive-index.v1':
        raise RecoveryError('Unknown index schema; inspect and explicitly normalise it first')
    if ledger.get('schema_version') != 'stage2a.batch-ledger.v1':
        raise RecoveryError('Unknown batch ledger schema; no status inference is permitted')
    for document in (index, ledger):
        if document.get('mapping_reviewed') is not True:
            raise RecoveryError('Metadata field/status mapping has not been explicitly reviewed')
        if not isinstance(document.get('source_metadata'), list) or not document['source_metadata']:
            raise RecoveryError('Normalised metadata must identify its original source metadata')
    if index.get('synthetic', False) != ledger.get('synthetic', False):
        raise RecoveryError('Mixed synthetic and research metadata')
    for member in index.get('members', []):
        for field in ('asset_path', 'archive', 'member'):
            relative(member[field])
        if type(member.get('size')) is not int or member['size'] < 0:
            raise RecoveryError('Member size must be a nonnegative integer')
        digest_value(member.get('sha256'), optional=True)
    for archive in ledger.get('archives', []):
        relative(archive['archive'])


def check_metadata_sources(index, ledger, backup):
    results = []
    for document in (index, ledger):
        for record in document['source_metadata']:
            path = no_symlinks(backup / relative(record['path']))
            expected = digest_value(record.get('sha256'))
            if not path.is_file() or sha256(path) != expected:
                raise RecoveryError('Original metadata absent or changed: ' + record['path'])
            results.append({'path': record['path'], 'sha256_verified_now': True})
    return results


def plan_recovery(manifest, index, ledger, backup, destination, selected=None, *, protected_roots=()):
    backup = no_symlinks(backup)
    destination = destination_root(destination, backup, protected_roots)
    validate_metadata(index, ledger)
    if manifest.get('synthetic', False) != index.get('synthetic', False):
        raise RecoveryError('Synthetic metadata cannot satisfy a research manifest')
    check_metadata_sources(index, ledger, backup)
    assets = manifest.get('assets', [])
    known = {a['path'] for a in assets}
    if selected and set(selected) - known:
        raise RecoveryError('Requested asset is not in the recovery manifest')
    if len(known) != len(assets):
        raise RecoveryError('Duplicate asset in recovery manifest')
    rows = []
    for asset in assets:
        logical = relative(asset['path'])
        if selected and logical not in selected:
            continue
        target = no_symlinks(destination / logical)
        row = {'asset_path': logical, 'required': bool(asset.get('required')),
               'destination': str(target), 'status': 'missing', 'issues': [],
               'archive_validation_recorded': False, 'archive_sha256_verified_now': False,
               'member_sha256_known': asset.get('sha256')}
        matches = [m for m in index['members'] if m['asset_path'] == logical]
        if len(matches) > 1:
            row.update(status='ambiguous', alternatives=[{'archive': m['archive'], 'member': m['member']} for m in matches])
        elif matches:
            member = matches[0]
            row.update(archive=member['archive'], member=member['member'], size=member['size'])
            archive_path = no_symlinks(backup / member['archive'])
            row['source_archive'] = str(archive_path)
            records = [a for a in ledger['archives'] if a['archive'] == member['archive']]
            row['status'] = 'ready'
            if member.get('type') != 'file':
                row['issues'].append('indexed_member_is_not_regular_file')
            if not str(archive_path).endswith(('.tar', '.tar.zst')):
                row['issues'].append('unsupported_archive_format')
            if not archive_path.is_file():
                row['issues'].append('archive_absent')
            if len(records) != 1:
                row['issues'].append('missing_or_ambiguous_ledger_entry')
            else:
                rec = records[0]
                row['archive_status_recorded'] = rec.get('status')
                row['archive_validation_status_recorded'] = rec.get('validation_status')
                row['validation_record'] = rec.get('validation_record')
                if rec.get('status') != 'complete' or rec.get('validation_status') != 'passed' or not rec.get('validation_record'):
                    row['issues'].append('archive_partial_or_validation_not_recorded')
                else:
                    row['archive_validation_recorded'] = True
                try:
                    row['archive_sha256_known'] = digest_value(rec.get('sha256'))
                except RecoveryError:
                    row['issues'].append('archive_checksum_unverifiable')
            expected = asset.get('sha256')
            indexed = member.get('sha256')
            if expected is not None:
                digest_value(expected)
            if expected and indexed and expected != indexed:
                row['issues'].append('asset_checksum_conflict')
            row['member_sha256_known'] = expected or indexed
            if target.exists():
                row['issues'].append('destination_exists_no_overwrite')
            if row['issues']:
                row['status'] = 'blocked'
        rows.append(row)
    discoveries = []
    for query in manifest.get('discovery_only', []):
        prefix = relative(query['prefix'].rstrip('/')) + '/'
        matches = [m for m in index['members'] if m['asset_path'].startswith(prefix)]
        discoveries.append({'prefix': prefix, 'purpose': query['purpose'],
                            'not_selected_for_extraction': True,
                            'matches': [{'asset_path': m['asset_path'], 'archive': m['archive'],
                                         'member': m['member'], 'size': m['size']} for m in matches]})
    blocking = [r for r in rows if r['status'] not in {'ready', 'missing'} or (r['required'] and r['status'] == 'missing')]
    pairs = [(r.get('archive'), r.get('member')) for r in rows if r.get('archive')]
    if len(pairs) != len(set(pairs)):
        raise RecoveryError('One archive member is aliased to several requested assets')
    return {'mode': 'dry_run', 'synthetic': index.get('synthetic', False),
            'backup_root': str(backup), 'destination_root': str(destination),
            'protected_roots': [str(p) for p in protected_roots],
            'eligible_for_explicit_extraction': not blocking and any(r['status'] == 'ready' for r in rows),
            'assets': rows, 'discovery': discoveries,
            'archive_member_headers_inspected': False,
            'note': 'Recorded validation is not new checksum verification. Missing optional assets are reported, never substituted.'}


def verify_archives(plan):
    checked = {}
    for row in plan['assets']:
        if row['status'] != 'ready':
            continue
        path = row['source_archive']
        if path not in checked:
            checked[path] = sha256(path)
        if checked[path] != row['archive_sha256_known']:
            raise RecoveryError('Archive checksum mismatch: ' + path)
        row['archive_sha256_verified_now'] = True
    return checked


@contextlib.contextmanager
def open_tar(path):
    if str(path).endswith('.tar'):
        with tarfile.open(path, mode='r|') as archive:
            yield archive
        return
    decoder = shutil.which('zstd')
    if not decoder:
        raise RecoveryError('tar.zst requires an existing zstd command; nothing was installed')
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen([decoder, '-q', '-d', '-c', '--', str(path)], stdout=subprocess.PIPE, stderr=errors)
        try:
            with tarfile.open(fileobj=process.stdout, mode='r|') as archive:
                yield archive
            while process.stdout.read(1024 * 1024):
                pass
            if process.wait() != 0:
                raise RecoveryError('zstd decoding failed: ' + str(path))
        finally:
            process.stdout.close()
            if process.poll() is None:
                process.terminate()
                process.wait()


def check_header(member):
    name = member.name
    # A leading ./ is a conventional tar spelling, never a logical asset path.
    if name.startswith('./'):
        name = name[2:]
    if member.isdir() and name in {'', '.'}:
        return None
    if member.isdir():
        name = name.rstrip('/')
    relative(name)
    if not (member.isfile() or member.isdir()) or member.issparse():
        raise RecoveryError('Link, device, sparse or special tar member rejected: ' + name)
    return name


def secure_parent(root, logical):
    root = no_symlinks(root)
    root.mkdir(parents=True, exist_ok=True)
    no_symlinks(root)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in relative(logical).split('/')[:-1]:
            try:
                os.mkdir(part, mode=0o700, dir_fd=fd)
            except FileExistsError:
                pass
            next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = next_fd
        return fd
    except BaseException:
        os.close(fd)
        raise


def execute_recovery(plan):
    if not plan['eligible_for_explicit_extraction']:
        raise RecoveryError('Plan has unresolved required, ambiguous, unsafe or existing destinations')
    verify_archives(plan)
    root = destination_root(plan['destination_root'], Path(plan['backup_root']), plan.get('protected_roots', ()))
    root.mkdir(parents=True, exist_ok=True)
    rows = [r for r in plan['assets'] if r['status'] == 'ready']
    grouped = {}
    for row in rows:
        grouped.setdefault(row['source_archive'], []).append(row)
    published = []
    # Stage only selected files. No extract()/extractall(), original modes or owners.
    with tempfile.TemporaryDirectory(prefix='.stage2a-staging-', dir=root) as scratch:
        staged = []
        for source, wanted in grouped.items():
            expected = {r['member']: r for r in wanted}
            found = set()
            archive_before = os.stat(source)
            with open_tar(source) as archive:
                for member in archive:
                    name = check_header(member)
                    if name not in expected:
                        continue
                    if name in found:
                        raise RecoveryError('Duplicate selected tar member: ' + name)
                    found.add(name)
                    row = expected[name]
                    if not member.isfile() or member.size != row['size']:
                        raise RecoveryError('Member type/size differs from index: ' + name)
                    path = Path(scratch) / str(len(staged))
                    digest = hashlib.sha256()
                    read = 0
                    with archive.extractfile(member) as incoming, open(path, 'xb') as outgoing:
                        for chunk in iter(lambda: incoming.read(1024 * 1024), b''):
                            outgoing.write(chunk)
                            digest.update(chunk)
                            read += len(chunk)
                    actual = digest.hexdigest()
                    if read != row['size'] or (row['member_sha256_known'] and actual != row['member_sha256_known']):
                        raise RecoveryError('Member content checksum/size mismatch: ' + name)
                    row['member_sha256_observed'] = actual
                    row['member_checksum_matches_record'] = actual == row['member_sha256_known'] if row['member_sha256_known'] else None
                    staged.append((path, row))
            if found != set(expected):
                raise RecoveryError('Indexed members absent from archive: ' + ', '.join(sorted(set(expected) - found)))
            after = os.stat(source)
            if (archive_before.st_ino, archive_before.st_size, archive_before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
                raise RecoveryError('Archive changed during reading')
            if sha256(source) != wanted[0]['archive_sha256_known']:
                raise RecoveryError('Archive checksum changed during extraction')
        # All chosen archives and contents passed before publishing any asset.
        for staged_path, row in staged:
            fd = secure_parent(root, row['asset_path'])
            try:
                os.chmod(staged_path, 0o600)
                os.link(staged_path, row['asset_path'].split('/')[-1], dst_dir_fd=fd, follow_symlinks=False)
                row['status'] = 'restored'
                published.append(row['asset_path'])
            except OSError as exc:
                raise RecoveryError('Publication stopped; already published assets are retained: ' + json.dumps(published) + '; ' + str(exc)) from exc
            finally:
                os.close(fd)
    plan.update(mode='explicit_extraction', archive_member_headers_inspected=True,
                restored=published, model_execution_authorized=False)
    return plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('manifest', 'index', 'ledger', 'backup-root', 'destination-root'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--protected-root', action='append', default=[], help='Read-only historical or code root; may repeat')
    parser.add_argument('--asset', action='append', help='Exact manifest asset path; may repeat')
    parser.add_argument('--verify-archives', action='store_true', help='Hash only archives selected by the plan; no extraction')
    parser.add_argument('--execute', action='store_true', help='Explicitly extract selected files; always verifies archive checksums')
    args = parser.parse_args(argv)
    try:
        plan = plan_recovery(read_json(args.manifest), read_json(args.index), read_json(args.ledger),
                             Path(args.backup_root), Path(args.destination_root), args.asset, protected_roots=args.protected_root)
        if args.execute:
            plan = execute_recovery(plan)
        elif args.verify_archives:
            verify_archives(plan)
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0 if plan['eligible_for_explicit_extraction'] else 2
    except (RecoveryError, OSError, KeyError, TypeError, json.JSONDecodeError, tarfile.TarError) as exc:
        print(json.dumps({'status': 'blocked', 'error': str(exc), 'model_execution_authorized': False}, ensure_ascii=False))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
