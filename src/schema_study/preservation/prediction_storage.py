"""Lossless immutable packing of accepted per-request prediction records.

No source files are removed. Partial/unaccepted inference remains resumable in
the original store. Offsets retain exact raw bytes, including multiline JSON.
"""
import hashlib
import json
import os
from pathlib import Path
import uuid
from schema_study.preservation.checkpoint_retention import atomic, bound, digest, identity, require, sync_dir


def iter_packed(path):
    root = Path(path)
    manifest = json.loads((root/'PACKED_PREDICTIONS.json').read_text())
    require((root/'COMPLETE').read_text().strip() == digest(root/'PACKED_PREDICTIONS.json'), 'Incomplete prediction pack')
    expected_files = {'PACKED_PREDICTIONS.json','COMPLETE'}
    expected_files.update(x[k] for x in manifest['shards'] for k in ['blob','index'])
    require({p.name for p in root.iterdir()} == expected_files, 'Unexpected/missing packed members')
    seen = set()
    for shard in manifest['shards']:
        for key in ['blob','index']:
            name=shard[key];require(Path(name).name==name and name not in ('.','..'), 'Unsafe shard path')
            p=root/name;require(not p.is_symlink() and digest(p)==shard[key+'_sha256'], 'Packed shard checksum mismatch')
        index=json.loads((root/shard['index']).read_text());position=0
        with (root/shard['blob']).open('rb') as stream:
            for entry in index:
                require(entry['offset']==position and entry['bytes']>0, 'Noncontiguous record index')
                data=stream.read(entry['bytes']);position+=entry['bytes']
                require(hashlib.sha256(data).hexdigest()==entry['sha256'], 'Raw prediction changed')
                require(manifest['source_snapshot']['files'].get(entry['source_name'])==entry['sha256'], 'Packed member not in accepted source')
                row=json.loads(data);rid=row['example_id']
                require(rid not in seen and row['request_id']==rid and row['binding']==manifest['binding'], 'Prediction identity/duplicate mismatch')
                require(entry['source_name']==identity(rid)+'.json', 'Source record filename differs')
                seen.add(rid);yield row
            require(not stream.read(1), 'Unindexed prediction bytes')
    require(len(seen)==manifest['records']==len(manifest['source_snapshot']['files']), 'Incomplete packed population')


def pack_predictions(source, destination, acceptance_ref, records_per_shard=1000):
    source=Path(source).resolve();destination=Path(destination)
    require(type(records_per_shard) is int and records_per_shard>0, 'Invalid shard size')
    require(not destination.exists() and not destination.resolve().is_relative_to(source), 'Packing destination must be new and separate')
    acceptance=bound(acceptance_ref)
    require(acceptance.get('status')=='ACCEPTED', 'Only accepted complete predictions may be packed')
    snapshot=bound(acceptance['source_snapshot_ref'])
    require(Path(snapshot['root']).resolve()==source and snapshot['binding']==acceptance['binding'], 'Accepted source identity differs')
    require(len(snapshot['files'])==acceptance['expected_records']>0, 'Accepted population incomplete')
    destination.parent.mkdir(parents=True,exist_ok=True)
    pending=destination.parent/('.pending-predictions-'+uuid.uuid4().hex);pending.mkdir()
    names=sorted(snapshot['files']);shards=[]
    for start in range(0,len(names),records_per_shard):
        number=len(shards);blob=pending/f'{number:06d}.records';index=[];offset=0
        with blob.open('xb') as stream:
            for name in names[start:start+records_per_shard]:
                require(Path(name).name==name and name not in ('.','..'), 'Unsafe source filename')
                p=source/name;require(not p.is_symlink(), 'Source links forbidden')
                raw=p.read_bytes();checksum=hashlib.sha256(raw).hexdigest()
                require(checksum==snapshot['files'][name], 'Accepted source file changed')
                stream.write(raw);index.append(dict(source_name=name,offset=offset,bytes=len(raw),sha256=checksum));offset+=len(raw)
            stream.flush();os.fsync(stream.fileno())
        ip=pending/f'{number:06d}.index.json';atomic(ip,index)
        shards.append(dict(blob=blob.name,blob_sha256=digest(blob),index=ip.name,index_sha256=digest(ip)))
    manifest=dict(version='packed-predictions-v1',binding=snapshot['binding'],records=len(names),shards=shards,
                  source_snapshot=snapshot,acceptance=acceptance,acceptance_ref=acceptance_ref,
                  source_deleted=False,original_raw_record_bytes_preserved=True)
    atomic(pending/'PACKED_PREDICTIONS.json',manifest)
    with (pending/'COMPLETE').open('x') as stream:
        stream.write(digest(pending/'PACKED_PREDICTIONS.json')+'\n');stream.flush();os.fsync(stream.fileno())
    require(sum(1 for _ in iter_packed(pending))==len(names), 'Packed readback failed')
    sync_dir(pending);os.rename(pending,destination);sync_dir(destination.parent)
    return destination
