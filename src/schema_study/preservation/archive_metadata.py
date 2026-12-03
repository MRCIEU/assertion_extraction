"""Strict interface for the actual Stage 3/4 member indexes and final ledger."""
import csv, io, re
from collections import Counter
from pathlib import Path
from schema_study.preservation.asset_recovery import RecoveryError, relative, digest_value

def parse_index(content):
    reader=csv.DictReader(io.StringIO(content))
    if reader.fieldnames!=['source_root','relative_path','batch_id']:
        raise RecoveryError('Unexpected real archive index columns')
    rows=list(reader); seen=set()
    for row in rows:
        if row['source_root'] not in ('home','storage'):raise RecoveryError('Unknown source_root')
        # Inventory may include POSIX colon names in unselected historical smoke files.
        # Extraction still uses recover_assets.relative without any relaxation.
        path=row['relative_path']
        if not path or path.startswith('/') or '\\' in path or any(c in ('', '.', '..') for c in path.split('/')) or any(ord(c)<32 for c in path):
            raise RecoveryError('Unsafe inventory path')
        relative(row['batch_id'])
        identity=(row['source_root'],row['relative_path'])
        if identity in seen:raise RecoveryError('Duplicate or ambiguous asset identity')
        seen.add(identity)
    return rows

def reconcile(before,after):
    a={(r['source_root'],r['relative_path'],r['batch_id']) for r in before}
    b={(r['source_root'],r['relative_path'],r['batch_id']) for r in after}
    ia={(x,y):z for x,y,z in a};ib={(x,y):z for x,y,z in b}
    if len(ia)!=len(before) or len(ib)!=len(after):raise RecoveryError('Duplicate or ambiguous identity')
    removed=sorted(ia.keys()-ib.keys());added=sorted(ib.keys()-ia.keys())
    changed=sorted(k for k in ia.keys()&ib.keys() if ia[k]!=ib[k])
    return {'stage3_rows':len(before),'stage4_rows':len(after),'unchanged':len(ia.keys()&ib.keys())-len(changed),
      'reassigned':len(changed),'removed':len(removed),'added':len(added),'triple_removed':len(a-b),'triple_added':len(b-a),
      'duplicate_or_ambiguous':0,'removed_identities':[list(k) for k in removed],
      'reassigned_identities':[{'identity':list(k),'before':ia[k],'after':ib[k]} for k in changed]}

def parse_ledger(content,sums_content):
    reader=csv.DictReader(io.StringIO(content),delimiter='\t')
    columns=['batch_id','status','archive_bytes','sha256','validated_at','file_count','logical_bytes','archive_filename']
    if reader.fieldnames!=columns:raise RecoveryError('Unexpected real ledger columns')
    rows=list(reader); sums={};seen=set()
    for line in sums_content.splitlines():
        if not line.strip():continue
        digest,name=line.split(maxsplit=1);name=name.lstrip('*');relative(name)
        if name in sums:raise RecoveryError('Duplicate SHA256SUMS entry')
        sums[name]=digest_value(digest)
    for row in rows:
        relative(row['archive_filename']);relative(row['batch_id'])
        if row['batch_id'] in seen:raise RecoveryError('Duplicate ledger batch')
        seen.add(row['batch_id'])
        if row['status']!='validated' or not row['validated_at']:raise RecoveryError('Unvalidated or partial archive')
        if digest_value(row['sha256'])!=sums.get(row['archive_filename']):raise RecoveryError('Ledger/SHA256SUMS disagreement')
        for key in ('archive_bytes','file_count','logical_bytes'):
            if not row[key].isdigit():raise RecoveryError('Invalid ledger size/count')
    return rows
