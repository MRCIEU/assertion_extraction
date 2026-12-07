"""Byte-bound reuse of historical validation, inside the canonical lock only.

No mutation API uses this cache. A failed read/validation discards all state.
The cache never returns its mutable historical snapshot to callers.
"""
import hashlib
import json
import os
import stat
from pathlib import Path
from schema_study.execution.resource_contract import digest, require, timestamp


def fingerprint(paths):
    result=[]
    for path in sorted(set(map(Path, paths))):
        require(not path.is_symlink(), 'Linked validation dependency')
        try:
            fd=os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        except FileNotFoundError:
            result.append((str(path), None)); continue
        with os.fdopen(fd, 'rb') as stream:
            before=os.fstat(stream.fileno())
            require(stat.S_ISREG(before.st_mode), 'Nonregular validation dependency')
            h=hashlib.sha256()
            for block in iter(lambda:stream.read(1048576), b''): h.update(block)
            after=os.fstat(stream.fileno()); current=path.stat()
            require((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)==
                    (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns) and
                    (after.st_dev,after.st_ino)==(current.st_dev,current.st_ino), 'Dependency changed while reading')
            result.append((str(path),h.hexdigest()))
    return tuple(result)


# Resource authority validators consume these evidence references. They are
# deliberately distinct from model/data asset inventories (which have their own gates).
AUTHORITY_REFERENCES={'parent_authority','resource_envelope','confirmation','source','specification',
    'source_specification','resource_permission','frozen_sample','resource_limits_amendment',
    'attempt_limit_confirmation','expiry_renewal','evidence'}

def authority_dependencies(approval):
    refs=[];seen=set();root=None
    def visit(ref,depth=0):
        nonlocal root
        require(depth<=32, 'Resource authority dependency chain too deep')
        path=Path(ref['path']);key=(str(path),ref['sha256'])
        if key in seen:return
        seen.add(key);require(path.is_absolute() and not path.is_symlink(), 'Unsafe authority evidence')
        raw=path.read_bytes();require(hashlib.sha256(raw).hexdigest()==ref['sha256'],'Authority dependency changed')
        refs.append(ref)
        try:value=json.loads(raw)
        except (ValueError,UnicodeDecodeError):return
        if root is None:root=value
        def scan(value):
            if isinstance(value,dict):
                for name,item in value.items():
                    if name in AUTHORITY_REFERENCES and isinstance(item,dict) and set(item)>={'path','sha256'}:visit(item,depth+1)
                    elif isinstance(item,(dict,list)):scan(item)
            elif isinstance(value,list):
                for item in value:scan(item)
        scan(value)
    if approval.get('delegated_work_package'):visit(approval['delegated_work_package'])
    return refs,root


class ValidatedHistory:
    def __init__(self):
        self.clear()
        self.full_validations=0
        self.cache_hits=0
    def clear(self):
        self.data=None; self.signature=None; self.paths=(); self.context=None; self.authority=None
    def live_authority_check(self,moment):
        if self.authority is None:return
        grant=self.authority
        require(grant.get('state')=='approved' and not grant.get('revoked'),'Delegated authority revoked')
        require(timestamp(grant['valid_from'])<=timestamp(moment)<timestamp(grant['valid_until']),
                'Delegated authority expired')
    def check(self, ledger, check, dependencies=()):
        # Called solely by ResourceLedger.check_runtime_claim with its lock held.
        try:
            context=digest([ledger.approval,ledger.profile,ledger.workload])
            extra=tuple(map(Path,dependencies))
            if self.data is not None and self.context==(context,extra) and fingerprint(self.paths)==self.signature:
                self.cache_hits+=1
            else:
                self.clear()
                require(not ledger.path.is_symlink(), 'Symlinked ledger')
                raw=ledger.path.read_bytes(); discovery=json.loads(raw)
                authority_refs,authority=authority_dependencies(ledger.approval)
                paths=[ledger.path,*extra,*[Path(x['path']) for x in authority_refs],*[ledger._marker(x) for x in ('intent.json','committed.json','snapshot.json')]]
                paths += [ledger._amendment_path(x['amendment']) for x in discovery.get('project_amendments',[])]
                before=fingerprint(paths)
                require(all(dict(before).get(x['path'])==x['sha256'] for x in authority_refs),'Authority changed during discovery')
                require(dict(before)[str(ledger.path)]==hashlib.sha256(raw).hexdigest(), 'Ledger changed during discovery')
                data=ledger._load()  # Existing complete historical validator, never replaced.
                after=fingerprint(paths)
                require(before==after, 'Dependencies changed during validation')
                self.data=data; self.paths=tuple(paths); self.signature=after; self.context=(context,extra)
                self.authority=authority
                self.full_validations+=1
            return check(self.data)  # Only the resource controller's live checks; returns no state.
        except BaseException:
            self.clear()
            raise
