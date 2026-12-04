"""Lossless immutable packing of accepted per-request prediction records.

No source files are removed. Partial/unaccepted inference remains resumable in
the original store. Offsets retain exact raw bytes, including multiline JSON.
"""
import hashlib
from contextlib import contextmanager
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


class IncrementalPredictionStore:
    """Transactional lossless record packing; one SQLite file, no raw-file retirement.

    The outer execution claim remains the sole writer authority. DELETE journal
    mode avoids shared-memory/WAL assumptions on the parallel filesystem. Each
    record commits with FULL synchronisation before generation may continue.
    """
    def __init__(self, root, binding):
        import sqlite3
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True);self.binding=binding
        marker=self.root/'INCREMENTAL_PREDICTIONS.json'
        expected={'version':'incremental-lossless-v1','binding':binding,'database':'predictions.sqlite'}
        require(not self.root.is_symlink(), 'Linked prediction root')
        if marker.exists():require(json.loads(marker.read_text())==expected,'Prediction binding differs')
        else:
            require(not list(self.root.glob('*.json')) and not (self.root/'predictions.sqlite').exists(), 'Existing output cannot be converted implicitly')
            atomic(marker,expected)
        require(not (self.root/'predictions.sqlite').is_symlink(),'Linked prediction container')
        with self.connect() as db:
            db.execute('CREATE TABLE IF NOT EXISTS records (name TEXT PRIMARY KEY, raw BLOB NOT NULL, sha256 TEXT NOT NULL)')
        sync_dir(self.root)

    @contextmanager
    def connect(self):
        import sqlite3
        db=sqlite3.connect(self.root/'predictions.sqlite')
        db.execute('PRAGMA journal_mode=DELETE');db.execute('PRAGMA synchronous=FULL')
        try:
            yield db
            db.commit()
        except BaseException:
            db.rollback();raise
        finally:db.close()

    def contains(self, example_id):
        with self.connect() as db:
            row=db.execute('SELECT raw,sha256 FROM records WHERE name=?',(identity(example_id)+'.json',)).fetchone()
        if row is None:return False
        _checked_record(identity(example_id)+'.json',*row,self.binding)
        return True

    def put_raw(self, name, raw, checksum):
        _checked_record(name,raw,checksum,self.binding)
        import sqlite3
        try:
            with self.connect() as db:db.execute('INSERT INTO records VALUES (?,?,?)',(name,raw,checksum))
        except sqlite3.IntegrityError as error:raise ValueError('Duplicate prediction commit') from error

    def put(self, example_id, record):
        from schema_study.design.joint_contract import canonical
        raw=(canonical({**record,'example_id':example_id,'request_id':example_id,'binding':self.binding})+'\n').encode()
        self.put_raw(identity(example_id)+'.json',raw,hashlib.sha256(raw).hexdigest())

    def import_resume(self, resume):
        inventory=bound(resume['manifest']);source=Path(resume['root'])
        require(inventory['binding']==self.binding and Path(inventory['root']).resolve()==source.resolve(),'Resume identity differs')
        if inventory.get('format')=='incremental-prediction-resume-v1':
            require(digest(source/'predictions.sqlite')==inventory['database_sha256'],'Resume container changed')
            rows=_incremental_raw(source)
        else:
            rows=((name,(source/name).read_bytes(),sha) for name,sha in inventory['files'].items())
        for name,raw,sha in rows:
            value=_checked_record(name,raw,sha,self.binding)
            if self.contains(value['example_id']):
                with self.connect() as db:old=db.execute('SELECT sha256 FROM records WHERE name=?',(name,)).fetchone()[0]
                require(old==sha,'Conflicting resumed record');continue
            self.put_raw(name,raw,sha)
        atomic(self.root/'resume_provenance.json',resume)


def _checked_record(name,raw,checksum,binding):
    require(Path(name).name==name and hashlib.sha256(raw).hexdigest()==checksum,'Changed prediction bytes')
    row=json.loads(raw);rid=row.get('example_id')
    require(rid and name==identity(rid)+'.json' and row.get('request_id')==rid and row.get('binding')==binding,'Prediction correspondence differs')
    return row


def _incremental_raw(root):
    import sqlite3
    root=Path(root);marker=json.loads((root/'INCREMENTAL_PREDICTIONS.json').read_text())
    require(marker['version']=='incremental-lossless-v1' and marker['database']=='predictions.sqlite','Unknown prediction container')
    path=root/'predictions.sqlite';require(path.is_file() and not path.is_symlink(),'Missing/linked prediction container')
    db=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)
    try:
        require(db.execute('PRAGMA quick_check').fetchone()==('ok',),'Prediction database integrity failure')
        for name,raw,sha in db.execute('SELECT name,raw,sha256 FROM records ORDER BY name'):
            _checked_record(name,raw,sha,marker['binding']);yield name,raw,sha
    finally:db.close()


def iter_incremental(root):
    for _,raw,_ in _incremental_raw(root):yield json.loads(raw)


def incremental_snapshot(root):
    root=Path(root).resolve();marker=json.loads((root/'INCREMENTAL_PREDICTIONS.json').read_text())
    files={name:sha for name,_,sha in _incremental_raw(root)}
    return {'format':'incremental-prediction-resume-v1','root':str(root),'binding':marker['binding'],
            'files':files,'database_sha256':digest(root/'predictions.sqlite'),
            'existing_failures_are_retained':True,'automatic_retries_authorised':False}
