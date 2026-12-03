"""Synthetic-only archive fixture. No research files, weights, or credentials."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile


def build(root, *, member='storage/data/synthetic.txt', kind='file', duplicate=False):
    root = Path(root)
    backup = root / 'synthetic_backup'
    (backup / 'archives').mkdir(parents=True)
    (backup / 'backup_metadata').mkdir()
    payload = b'SYNTHETIC fixture only. Not a research asset.\n'
    archive = backup / 'archives/synthetic.tar'
    with tarfile.open(archive, 'w') as tar:
        info = tarfile.TarInfo(member)
        if kind == 'symlink':
            info.type, info.linkname = tarfile.SYMTYPE, '/etc/passwd'
            tar.addfile(info)
        elif kind == 'hardlink':
            info.type, info.linkname = tarfile.LNKTYPE, 'outside'
            tar.addfile(info)
        elif kind == 'device':
            info.type = tarfile.CHRTYPE
            tar.addfile(info)
        else:
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
            if duplicate:
                tar.addfile(info, io.BytesIO(payload))
    sources = []
    for name, content in [('synthetic_index.csv', 'asset,archive,member\nSYNTHETIC,SYNTHETIC,SYNTHETIC\n'), ('synthetic_ledger.tsv', 'archive\tstate\nSYNTHETIC\tSYNTHETIC\n')]:
        path = backup / 'backup_metadata' / name
        path.write_text(content)
        sources.append({'path': str(path.relative_to(backup)), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    index = {'schema_version': 'stage2a.archive-index.v1', 'synthetic': True, 'mapping_reviewed': True,
             'source_metadata': sources[:1], 'members': [{'asset_path': 'storage/data/synthetic.txt',
             'archive': 'archives/synthetic.tar', 'member': member, 'size': len(payload), 'type': 'file',
             'sha256': hashlib.sha256(payload).hexdigest()}]}
    ledger = {'schema_version': 'stage2a.batch-ledger.v1', 'synthetic': True, 'mapping_reviewed': True,
              'source_metadata': sources[1:], 'archives': [{'archive': 'archives/synthetic.tar',
              'status': 'complete', 'validation_status': 'passed', 'validation_record': 'SYNTHETIC generated fixture',
              'sha256': hashlib.sha256(archive.read_bytes()).hexdigest()}]}
    manifest = {'schema_version': 'stage2a.recovery-manifest.v1', 'synthetic': True,
                'assets': [{'path': 'storage/data/synthetic.txt', 'required': True, 'sha256': hashlib.sha256(payload).hexdigest()}]}
    for name, value in [('index.normalized.json', index), ('ledger.normalized.json', ledger), ('manifest.synthetic.json', manifest)]:
        (root / name).write_text(json.dumps(value, indent=2) + '\n')
    return manifest, index, ledger, backup, root / 'synthetic_destination'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    build(root)
    print(json.dumps({'synthetic': True, 'output': str(root), 'research_assets': False}))
