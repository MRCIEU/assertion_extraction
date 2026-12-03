"""Explicit-member preservation inventories and CPU readback verification.

No network transfer, archive creation, deletion, or RDSF write is performed.
"""
from pathlib import Path
from schema_study.preservation.checkpoint_retention import digest, identity, require


def inventory(root, members, destination_root):
    root=Path(root).resolve();rows=[]
    require(len(members)==len(set(members)) and members, 'Empty/duplicate preservation members')
    for name in sorted(members):
        p=root/name
        require(not Path(name).is_absolute() and p.resolve().is_relative_to(root) and p.is_file() and not p.is_symlink(), 'Unsafe preservation member')
        rows.append(dict(name=name,bytes=p.stat().st_size,sha256=digest(p)))
    result=dict(version='research-preservation-v1',source_root=str(root),destination_root=str(destination_root),
                members=rows,total_bytes=sum(x['bytes'] for x in rows),transfer_authorised=False)
    return {**result,'inventory_sha256':identity(result)}


def verify_readback(expected, readback_root, transport_receipt):
    body={k:v for k,v in expected.items() if k!='inventory_sha256'}
    require(identity(body)==expected['inventory_sha256'], 'Preservation inventory changed')
    require(transport_receipt.get('readback_source')==expected['destination_root']
            and transport_receipt.get('inventory_sha256')==expected['inventory_sha256']
            and transport_receipt.get('transfer_completed') is True, 'Destination readback not evidenced')
    root=Path(readback_root).resolve();actual=[]
    for p in root.rglob('*'):
        require(not p.is_symlink(), 'Readback link forbidden')
        if p.is_file():actual.append(str(p.relative_to(root)))
    require(set(actual)=={x['name'] for x in expected['members']}, 'Destination member inventory incomplete or has extras')
    for entry in expected['members']:
        p=root/entry['name']
        require(not Path(entry['name']).is_absolute() and p.resolve().is_relative_to(root), 'Unsafe readback name')
        require(p.stat().st_size==entry['bytes'] and digest(p)==entry['sha256'], 'Destination content differs')
    return dict(status='VERIFIED_READBACK',inventory_sha256=expected['inventory_sha256'],
                destination_root=expected['destination_root'],members_verified=len(actual),
                bytes_verified=expected['total_bytes'],institutional_backup_success_inferred=False,
                source_deletion_authorised=False)
