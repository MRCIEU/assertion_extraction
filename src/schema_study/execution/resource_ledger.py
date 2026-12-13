"""One durable project ledger, atomic reservations, no scheduler submission."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path

from schema_study.execution.resource_contract import COUNTERS, ResourceError, bind_workload, digest, require, timestamp, utc_now, validate_approval, validate_profile, validate_proposal
from schema_study.execution.slurm_accounting import allocated_cost
from schema_study.execution.ledger_lock import ledger_lock, PROTOCOL

from schema_study.execution.resource_project_amendment import effective_project, validate_amendment

OPEN = {"reserved", "submitting", "pending", "running", "accounting_wait"}


class ResourceLedger:
    """All stages must use the same canonical path and verified lock domain.

    The file is never silently recreated. A submitting reservation cannot be
    released just because no scheduler row is currently visible. This API does
    not issue sbatch; a future Stage 4C bridge must persist begin_submission
    before its single submission attempt and bind the returned job ID afterwards.
    """
    def __init__(self, path, approval, profile, workload):
        self.path = Path(path).resolve()
        self.approval = copy.deepcopy(approval)
        self.profile = copy.deepcopy(profile)
        self.workload = copy.deepcopy(workload)
        require(digest(workload) == approval["matrix_sha256"], "Frozen matrix missing or changed")
        validate_profile(approval, profile)
        require(self.path == Path(approval["ledger_path"]).resolve(), "Noncanonical project ledger")

    @contextmanager
    def _locked(self):
        require(self.path.parent.is_dir(), "Ledger directory missing; initialise explicitly")
        with ledger_lock(self.path.with_suffix(self.path.suffix + ".lock")):
            yield

    def _save(self, data):
        descriptor, name = tempfile.mkstemp(prefix=self.path.name + ".", dir=self.path.parent)
        try:
            with os.fdopen(descriptor, "w") as handle:
                json.dump(data, handle, sort_keys=True, allow_nan=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(name, self.path)
            parent = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(parent)
            finally:
                os.close(parent)
        finally:
            if os.path.exists(name):
                os.unlink(name)

    def _marker(self, suffix):
        return self.path.with_name(self.path.name + '.v21-' + suffix)

    def _load(self):
        try:
            require(not self.path.is_symlink(), "Symlinked ledger")
            data = json.loads(self.path.read_text())
        except (OSError, ValueError) as exc:
            raise ResourceError("Ledger missing/unreadable; do not recreate or submit") from exc
        if data.get('version') == 'resource-ledger-v2':
            require(not self._marker('intent.json').exists() and not self._marker('committed.json').exists(),
                    'Migration pending or rollback detected; explicit migration recovery required')
        elif data.get('version') == 'resource-ledger-v2.1':
            require(self._marker('committed.json').is_file(), 'Migration commit not durable; recover migration first')
            committed = json.loads(self._marker('committed.json').read_text())
            require(committed == data['migration'], 'Migration receipt differs')
            snapshot = self._marker('snapshot.json')
            require(snapshot.is_file() and not snapshot.is_symlink()
                    and hashlib.sha256(snapshot.read_bytes()).hexdigest() == committed['original_sha256'], 'Migration snapshot missing/corrupt')
            require(digest(data['migration_approval']) == committed['migration_approval_sha256']
                    and digest(data['project_approval']) == committed['project_approval_sha256'], 'Migration/project grant changed')
            original = json.loads(snapshot.read_text())
            original_phase = data['phases'].get(original['approval_sha256'], {})
            require(original_phase.get('sha256') == data['migration_approval']['original_bundle_sha256'], 'Original approval/workload/profile lost')
            require(data['events'][:len(original['events'])] == original['events'], 'Historical events lost')
            require(all(k in data['entries'] and data['entries'][k]['proposal'] == v['proposal']
                        and data['entries'][k].get('actual_gpu_seconds',0) >= v.get('actual_gpu_seconds',0)
                        for k,v in original['entries'].items()), 'Historical usage lost')
            require(all(data['receipts'].get(k) == v for k,v in original['receipts'].items()), 'Historical accepted outputs lost')
        self._validate_data(data)
        for record in data.get('project_amendments',[]):
            evidence=self._amendment_path(record['amendment'])
            require(evidence.is_file() and json.loads(evidence.read_text())==record,'Project amendment evidence missing/changed')
        return data

    def _validate_data(self, data):
        require(self.approval.get("workload_scope") != "cuda_diagnostic" or data.get("version") == "resource-ledger-v2.1",
                "Diagnostic requires explicit v2.1 migration")
        require(data.get('locking_protocol') == PROTOCOL, 'Wrong ledger locking protocol')
        require(data.get('project_id') == self.approval['project_id'], 'Wrong project')
        require(isinstance(data.get('entries'),dict) and isinstance(data.get('events'),list)
                and isinstance(data.get('receipts'),dict) and isinstance(data.get('blocked'),list), 'Corrupt ledger')
        if data.get('version') == 'resource-ledger-v2':
            require(data.get('approval_sha256') == digest(self.approval), 'Approval changed; explicit migration required')
            require(data.get('budget_id') == self.approval['budget_id'], 'Wrong project budget')
        else:
            from schema_study.execution.resource_phases import bundle, validate_project
            require(data.get('version') == 'resource-ledger-v2.1', 'Unknown ledger version; explicit migration required')
            validate_project(effective_project(data),self.approval)
            require(digest(self.approval) in data['phases'], 'Approval phase is not registered')
            require(set(data['entry_phases']) == set(data['entries']), 'Missing historical phase binding')
            require(data['phases'][digest(self.approval)] == bundle(self.approval,self.profile,self.workload), 'Current phase assets differ')
            for key,phase in data['phases'].items():
                require(key == digest(phase['approval']) and phase == bundle(phase['approval'],phase['profile'],phase['workload']), 'Corrupt historical phase')
                require(phase['approval']['project_id'] == data['project_id']
                        and Path(phase['approval']['ledger_path']).resolve() == self.path, 'Historical project/path changed')
        for key, entry in data['entries'].items():
            approval, workload = self._entry_context(data,key)
            require(key == entry['proposal']['execution_id'], 'Corrupt execution identity')
            require(key == digest({k:v for k,v in entry['proposal'].items() if k!='execution_id'}), 'Corrupt proposal digest')
            bind_workload(approval,entry['proposal'],workload)
            require(entry['proposal']['scheduler'] == approval['scheduler'], 'Historical scheduler changed')
            require(entry['state'] in OPEN | {'settled','released'}, 'Unknown ledger state')
            require(entry['reserved_gpu_seconds'] == entry['proposal']['gpus'] * entry['proposal']['walltime_seconds'], 'Corrupt reservation')
            if entry['state']=='settled':
                require(type(entry.get('actual_gpu_seconds')) is int and entry['actual_gpu_seconds']>=0, 'Missing settled usage')
        for receipt in data['receipts'].values():
            require(receipt.get('accepted') is True and re.fullmatch(r'[0-9a-f]{64}',receipt.get('artifact_sha256','')) is not None, 'Corrupt accepted receipt')
        self._accepted_work(data)

    def _entry_context(self, data, key):
        if data['version']=='resource-ledger-v2': return self.approval,self.workload
        phase=data['phases'][data['entry_phases'][key]]
        return phase['approval'],phase['workload']

    def _owned_entry(self, data, key):
        entry=data['entries'].get(key)
        if entry is not None and data['version']=='resource-ledger-v2.1':
            require(data['entry_phases'][key]==digest(self.approval), 'Operation belongs to another approval phase')
        return entry

    def _exclusive_durable(self, path, raw):
        """Immutable migration evidence, never overwritten, under the canonical lock."""
        if path.exists():
            require(not path.is_symlink() and path.read_bytes()==raw, 'Migration evidence changed')
            return
        fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o400)
        with os.fdopen(fd,'wb') as stream:
            stream.write(raw);stream.flush();os.fsync(stream.fileno())
        parent=os.open(path.parent,os.O_RDONLY)
        try:os.fsync(parent)
        finally:os.close(parent)

    def migrate_to_v21(self, migration, project, new_approval, new_profile, new_workload, *, now=None):
        """Explicit one-way migration. Never invoked by initialize/reserve or runtime.

        Interrupted snapshot/intent/commit stages are recoverable with the same
        approvals. A committed marker prohibits restoring a v2 snapshot. There
        is no rollback or budget-reset operation.
        """
        from schema_study.execution.resource_phases import bundle, validate_phase, validate_project
        moment=now or utc_now()
        validate_project(project,self.approval,now=moment)
        require(migration.get('version')=='resource-migration-approval-v1' and migration.get('state')=='approved'
                and migration.get('authority') and migration.get('statement'), 'Explicit migration approval required')
        require(timestamp(migration['valid_from'])<=timestamp(moment)<timestamp(migration['valid_until']), 'Migration approval expired')
        require(migration['ledger_path']==str(self.path) and migration['project_id']==self.approval['project_id'], 'Wrong migration target')
        require(migration['original_approval_sha256']==digest(self.approval)
                and migration['original_bundle_sha256']==bundle(self.approval,self.profile,self.workload)['sha256']
                and migration['project_approval_sha256']==digest(project)
                and migration['new_phase_sha256']==digest(new_approval), 'Migration grant assets differ')
        receipt={'original_sha256':migration['original_ledger_sha256'],'migration_approval_sha256':digest(migration),
                 'project_approval_sha256':digest(project),'new_phase_sha256':digest(new_approval)}
        encoded=(json.dumps(receipt,sort_keys=True)+'\n').encode()
        with self._locked():
            require(self.path.is_file() and not self.path.is_symlink(), 'Original ledger missing; cannot migrate')
            raw=self.path.read_bytes()
            try:data=json.loads(raw)
            except ValueError as exc:raise ResourceError('Corrupt migration source') from exc
            if data.get('version')=='resource-ledger-v2.1':
                require(data['migration']==receipt, 'Different migration already applied')
                self._validate_data(data)
                require(self._marker('intent.json').read_bytes()==encoded
                        and hashlib.sha256(self._marker('snapshot.json').read_bytes()).hexdigest()==receipt['original_sha256'], 'Migration evidence incomplete')
                self._exclusive_durable(self._marker('committed.json'),encoded)
                return self._summary(self._load())
            require(not self._marker('committed.json').exists(), 'Rollback to v2 prohibited')
            require(hashlib.sha256(raw).hexdigest()==receipt['original_sha256'], 'Original ledger bytes differ')
            self._validate_data(data)
            require(project['total_gpu_seconds']>=self._summary(data)['completed_gpu_seconds']+self._summary(data)['outstanding_gpu_seconds'], 'Project grant below existing commitments')
            converted=copy.deepcopy(data)
            converted.update(version='resource-ledger-v2.1',project_approval=copy.deepcopy(project),
                phases={digest(self.approval):bundle(self.approval,self.profile,self.workload)},
                entry_phases={k:digest(self.approval) for k in data['entries']},migration=receipt,
                migration_approval=copy.deepcopy(migration))
            self._register_phase(converted,new_approval,new_profile,new_workload,now=moment)
            self._event(converted,'migrate_v21',receipt=receipt)
            self._exclusive_durable(self._marker('snapshot.json'),raw)
            self._exclusive_durable(self._marker('intent.json'),encoded)
            self._save(converted)
            self._exclusive_durable(self._marker('committed.json'),encoded)
            return self._summary(self._load())

    def _register_phase(self, data, approval, profile, workload, *, now):
        from schema_study.execution.resource_phases import validate_phase, scientific_key
        phase=validate_phase(data,approval,profile,workload,now=now);key=digest(approval)
        if key in data['phases']:
            require(data['phases'][key]==phase, 'Registered phase changed')
            return
        require(all(p['approval']['approval_id']!=approval['approval_id'] and p['approval']['budget_id']!=approval['budget_id']
                    for p in data['phases'].values()), 'Phase approval/budget IDs must be distinct')
        known={u['unit_id']:scientific_key(u) for p in data['phases'].values() for u in p['workload']['units']}
        require(all(u['unit_id'] not in known or known[u['unit_id']]==scientific_key(u) for u in workload['units']), 'Scientific unit identity reused for changed work')
        data['phases'][key]=copy.deepcopy(phase)
        self._event(data,'register_phase',approval_sha256=key,project_ceiling_unchanged=effective_project(data)['total_gpu_seconds'])

    def register_phase(self, approval, profile, workload, *, now=None):
        with self._locked():
            data=self._load()
            require(data['version']=='resource-ledger-v2.1', 'Explicit migration required first')
            self._register_phase(data,approval,profile,workload,now=now or utc_now())
            self._save(data)

    def _amendment_path(self, amendment):
        return self.path.with_name(self.path.name+'.project-amendment-'+digest(amendment)+'.json')

    def amend_project(self, amendment, project, *, now=None):
        """Explicit approved append; no edits to original migration/project grants."""
        moment=now or utc_now()
        with self._locked():
            data=self._load()
            require(data['version']=='resource-ledger-v2.1','Project amendment needs v2.1')
            record={'amendment':copy.deepcopy(amendment),'project':copy.deepcopy(project)}
            if record in data.get('project_amendments',[]):return self._summary(data)
            validate_amendment(amendment,project,effective_project(data),self.approval,now=moment)
            require(hashlib.sha256(self.path.read_bytes()).hexdigest()==amendment['previous_ledger_sha256'],
                    'Ledger changed before explicit project amendment')
            summary=self._summary(data)
            require(not summary['blocked'],'Resolve accounting discrepancies before amendment')
            if 'temporary_concurrency' in project:
                from schema_study.execution.resource_project_amendment import validate_temporary_concurrency
                validate_temporary_concurrency(data,project,effective_project(data),now=moment)
            elif amendment.get('additive_budget_only') is True:
                from schema_study.execution.resource_project_amendment import validate_live_budget_extension
                validate_live_budget_extension(amendment,project,effective_project(data))
            elif amendment.get('operating_limits_only') is True:
                from schema_study.execution.resource_project_amendment import validate_live_operating_limits
                validate_live_operating_limits(amendment,project,effective_project(data))
            else:
                require(summary['open_allocations']==0,'Settle current allocations before amendment')
            require(project['total_gpu_seconds']>=summary['completed_gpu_seconds'],'Amendment cannot erase historical spend')
            self._exclusive_durable(self._amendment_path(amendment),(json.dumps(record,sort_keys=True)+'\n').encode())
            data.setdefault('project_amendments',[]).append(record)
            self._event(data,'project_amendment',amendment_sha256=digest(amendment))
            self._save(data)
            return self._summary(self._load())

    def accounting_since(self):
        with self._locked():return self._load()['created_at']

    @staticmethod
    def _event(data, kind, **values):
        data["events"].append({"at": utc_now(), "kind": kind, **values})

    def initialize(self, *, now=None):
        require(self.approval.get("workload_scope") != "cuda_diagnostic", "Diagnostic cannot initialise a competing ledger")
        validate_approval(self.approval, now=now)
        with self._locked():
            require(not self.path.exists() and not any(self._marker(x).exists() for x in ("snapshot.json","intent.json","committed.json")), "Ledger already exists or migration evidence remains; never reset project usage")
            self._save({"version": "resource-ledger-v2", "locking_protocol": PROTOCOL, "project_id": self.approval["project_id"],
                        "budget_id": self.approval["budget_id"], "approval_sha256": digest(self.approval),
                        "created_at": now or utc_now(), "entries": {}, "receipts": {}, "events": [], "blocked": []})

    def _snapshot_check(self, data, snapshot, now):
        require(isinstance(snapshot, dict) and snapshot.get("complete") is True, "Missing scheduler state")
        require(snapshot.get("cluster") == self.approval["scheduler"]["cluster"], "Wrong scheduler cluster")
        require(0 <= now - timestamp(snapshot["captured_at"]) <= 30, "Stale scheduler snapshot")
        require(timestamp(snapshot["since"]) <= timestamp(data["created_at"]), "Accounting window omits ledger history")
        require(isinstance(snapshot.get("queue"), list) and isinstance(snapshot.get("accounting"), list), "Missing scheduler rows")
        known_tokens = {e["token"] for e in data["entries"].values()}
        for row in snapshot["queue"]:
            require(not row["has_gpu"] or row["token"] in known_tokens, "Untracked GPU job blocks project concurrency")
        prefix = "rsrc-" + digest(self.approval["project_id"])[:12] + "-"
        for row in snapshot["accounting"]:
            require(not row["token"].startswith(prefix) or row["token"] in known_tokens,
                    "Unknown project allocation; ledger history incomplete")

    def _reconcile(self, data, snapshot, now):
        self._snapshot_check(data, snapshot, now)
        issues = []
        for execution_id, entry in data["entries"].items():
            original_approval, _ = self._entry_context(data, execution_id)
            token = entry["token"]
            queue = [r for r in snapshot["queue"] if r["token"] == token]
            records = [r for r in snapshot["accounting"] if r["token"] == token]
            ids = {r["job_id"] for r in queue + records}
            if len(ids) > 1 or len(records) > 1:
                issues.append("Duplicate scheduler submission: " + execution_id)
                continue
            if entry["state"] in {"reserved", "released"}:
                if ids:
                    issues.append("Submission without durable intent: " + execution_id)
                continue
            if not ids:
                # Includes an uncertain submission and a job which left squeue before sacct arrived.
                issues.append("Scheduler record missing: " + execution_id)
                continue
            job_id = next(iter(ids))
            if entry.get("job_id") not in (None, job_id):
                issues.append("Job identity changed: " + execution_id)
                continue
            entry["job_id"] = job_id
            if any(r.get(k) != original_approval["scheduler"][k] for r in queue + records for k in ("cluster", "account", "partition")):
                issues.append("Scheduler scope mismatch: " + execution_id)
                continue
            record = records[0] if records else None
            if record:
                entry["accounting"] = record
                if (0 if original_approval.get("synthetic_cpu_only") is True and record["requested_gpus"] is None else record["requested_gpus"]) != entry["proposal"]["gpus"]:
                    issues.append("Requested GPU mismatch: " + execution_id)
                if record["allocated_gpus"] not in (None, 0, entry["proposal"]["gpus"]):
                    issues.append("Allocated GPU mismatch: " + execution_id)
                try:
                    cost = allocated_cost(record, now=now, synthetic_cpu_only=original_approval.get("synthetic_cpu_only") is True)
                except ResourceError as exc:
                    issues.append(str(exc) + ": " + execution_id)
                    continue
                if cost is not None and not queue:
                    previous = entry.get("actual_gpu_seconds")
                    if previous is not None and previous != cost:
                        issues.append("Accounting correction requires review: " + execution_id)
                    entry["actual_gpu_seconds"] = max(cost, previous or 0)
                    entry["state"] = "settled"
                    if cost > entry["reserved_gpu_seconds"]:
                        issues.append("Actual allocation exceeded reservation: " + execution_id)
                    continue
            if entry["state"] == "settled":
                issues.append("Completed allocation changed or reappeared: " + execution_id)
            else:
                entry["state"] = ("pending" if queue[0]["state"] == "PENDING" else "running") if queue else "accounting_wait"
        # Allocation mismatches persist until an explicit audited repair; missing records can resolve.
        persistent = [i for i in data.get("blocked", []) if not i.startswith("Scheduler record missing:")]
        data["blocked"] = sorted(set(persistent + issues))
        self._event(data, "reconcile", snapshot_sha256=digest(snapshot), blocked=data["blocked"])

    def _summary(self, data):
        entries=list(data['entries'].values())
        multi=data['version']=='resource-ledger-v2.1'
        phase_entries=[e for key,e in data['entries'].items() if not multi or data['entry_phases'][key]==digest(self.approval)]
        completed=sum(e.get('actual_gpu_seconds',0) for e in entries if e['state']=='settled')
        reserved=sum(e['reserved_gpu_seconds'] for e in entries if e['state'] in OPEN)
        phase_completed=sum(e.get('actual_gpu_seconds',0) for e in phase_entries if e['state']=='settled')
        phase_reserved=sum(e['reserved_gpu_seconds'] for e in phase_entries if e['state'] in OPEN)
        ceiling=effective_project(data)['total_gpu_seconds'] if multi else self.approval['total_gpu_seconds']
        counts={k:sum(e['proposal'][k] for e in phase_entries if e['state']!='released') for k in COUNTERS}
        return {'completed_gpu_seconds':completed,'outstanding_gpu_seconds':reserved,
                'remaining_gpu_seconds':ceiling-completed-reserved,'project_gpu_ceiling_seconds':ceiling,
                'completed_gpu_hours':completed/3600,'outstanding_gpu_hours':reserved/3600,
                'phase_completed_gpu_seconds':phase_completed,'phase_outstanding_gpu_seconds':phase_reserved,
                'phase_remaining_gpu_seconds':self.approval['total_gpu_seconds']-phase_completed-phase_reserved,
                'open_allocations':sum(e['state'] in OPEN for e in entries),'workload_consumed_or_reserved':counts,
                'project_workload_consumed_or_reserved':{k:sum(e['proposal'][k] for e in entries if e['state']!='released') for k in COUNTERS},
                'states':{state:sum(e['state']==state for e in entries) for state in sorted(OPEN|{'settled','released'})},
                'blocked':data['blocked']}

    def _accepted_work(self, data):
        from schema_study.execution.resource_phases import scientific_key
        accepted={}
        for execution_id,entry in data['entries'].items():
            _,workload=self._entry_context(data,execution_id)
            for unit in workload['units']:
                uid=unit['unit_id']
                receipt=data['receipts'].get(uid)
                if uid in entry['proposal']['unit_ids'] and receipt is not None and receipt['unit_sha256']==digest(unit):
                    accepted[scientific_key(unit)]={'unit_id':uid,'receipt':receipt,'execution_id':execution_id}
        require({v['unit_id'] for v in accepted.values()}==set(data['receipts']), 'Accepted receipt lost its original work binding')
        return accepted

    def reusable_outputs(self, unit_ids):
        """Return original acceptance references; no reservation, generation or copying."""
        from schema_study.execution.resource_phases import scientific_key
        with self._locked():
            data=self._load();accepted=self._accepted_work(data)
            known={u['unit_id']:u for u in self.workload['units']}
            require(set(unit_ids)<=set(known), 'Unknown requested work')
            return {uid:copy.deepcopy(accepted[scientific_key(known[uid])]) for uid in unit_ids if scientific_key(known[uid]) in accepted}

    def _attempt_check(self, data, proposal, *, now=None):
        if self.approval.get('delegated_work_package'):
            from schema_study.execution.work_package_authority import validate_derived_attempt
            validate_derived_attempt(data,self.approval,self.profile,self.workload,proposal,now=now)
        from schema_study.execution.resource_phases import scientific_key, frozen_retry_key, validate_project
        attempt={k:proposal.get(k) for k in ('attempt_id','execution_id','retry_of')}
        require(attempt in self.approval.get('execution_attempts',[]), 'Exact execution attempt not explicitly approved')
        require(not any(e['proposal'].get('attempt_id')==attempt['attempt_id'] for e in data['entries'].values()), 'Attempt identity already used')
        require(not any(e['state']!='released' and e['proposal']['output_destination']==proposal['output_destination'] for e in data['entries'].values()), 'New attempt must preserve prior output destinations')
        known={u['unit_id']:u for u in self.workload['units']}
        keys={scientific_key(known[u]) for u in proposal['unit_ids']}
        require(not keys.intersection(self._accepted_work(data)), 'Accepted scientific outputs must be reused, not rerun')
        collisions=[]
        encoder_recovery=self.approval.get('encoder_recovery')
        planned_predecessors=[]
        for key,entry in data['entries'].items():
            if entry['state']=='released':continue
            _,workload=self._entry_context(data,key)
            old={scientific_key(u) for u in workload['units'] if u['unit_id'] in entry['proposal']['unit_ids']}
            explicit_rebinding=proposal.get('frozen_input_retry') is True and key in attempt['retry_of']
            if explicit_rebinding:
                prior=[u for u in workload['units'] if u['unit_id'] in entry['proposal']['unit_ids']]
                require({frozen_retry_key(u) for u in prior}=={frozen_retry_key(known[u]) for u in proposal['unit_ids']},
                        'Frozen-input retry changed scientific work')
                require(not any(u['unit_id'] in data['receipts'] for u in prior),'Accepted scientific outputs must be reused, not rerun')
            functional_recovery=encoder_recovery is not None and key in attempt['retry_of']
            if functional_recovery:
                from schema_study.execution.validation_recovery import validate_encoder_recovery
                validate_encoder_recovery(encoder_recovery,data=data,approval=self.approval,workload=self.workload,proposal=proposal)
                collisions.append(key)
                continue
            if keys.intersection(old) and proposal.get('planned_continuation'):
                from schema_study.execution.planned_continuation import validate
                validate(data,self.approval,proposal,key)
                planned_predecessors.append(key)
                continue
            if keys.intersection(old) or explicit_rebinding:
                require(entry['state']=='settled' and entry.get('accounting',{}).get('state') in
                        {'FAILED','CANCELLED','TIMEOUT','NODE_FAIL','OUT_OF_MEMORY','PREEMPTED','BOOT_FAIL','DEADLINE'},
                        'Existing work is open, successful, or lacks failed-attempt accounting')
                collisions.append(key)
        if proposal.get('planned_continuation'):
            require(len(planned_predecessors)==1, 'Exactly one accepted predecessor required')
        require(set(attempt['retry_of'])==set(collisions), 'Retry approval must bind all and only prior failed attempts')

    def summary(self):
        with self._locked():
            return self._summary(self._load())

    def reconcile(self, snapshot, *, now=None):
        with self._locked():
            data = self._load()
            self._reconcile(data, snapshot, timestamp(now or utc_now()))
            self._save(data)
            return self._summary(data)

    def reserve(self, proposal, snapshot, *, now=None):
        cost = validate_proposal(self.approval, proposal, now=now)
        bind_workload(self.approval, proposal, self.workload)
        with self._locked():
            data = self._load()
            self._reconcile(data, snapshot, timestamp(now or utc_now()))
            self._save(data)  # Retain newly observed accounting even if the proposal is refused.
            require(not data["blocked"], "Unresolved ledger/scheduler discrepancies")
            require(set(proposal.get("depends_on", [])) <= set(data["receipts"]), "Verified dependency receipts missing")
            key = proposal["execution_id"]
            require(key not in data["entries"], "Duplicate execution identity")
            if data['version']=='resource-ledger-v2.1':
                from schema_study.execution.resource_phases import validate_project
                validate_project(effective_project(data),self.approval,now=now or utc_now())
                require(timestamp(now or utc_now())+proposal['walltime_seconds']<=timestamp(effective_project(data)['valid_until']), 'Allocation exceeds project approval lifetime')
                self._attempt_check(data,proposal,now=now or utc_now())
            else:
                claimed = {u for e in data['entries'].values() if e['state']!='released' for u in e['proposal']['unit_ids']}
                require(not claimed.intersection(proposal['unit_ids']), 'Work already claimed; retries need separate explicit approval')
            summary = self._summary(data)
            project_limit=effective_project(data)['max_concurrency'] if data['version']=='resource-ledger-v2.1' else self.approval['max_concurrency']
            if data['version']=='resource-ledger-v2.1':
                from schema_study.execution.resource_project_amendment import reservation_concurrency_limit
                project_limit=reservation_concurrency_limit(data,proposal,now=now or utc_now())
            require(summary["open_allocations"] < project_limit, "Project concurrency exceeded")
            phase_open=sum(e['state'] in OPEN for k,e in data['entries'].items()
                           if data['version']!='resource-ledger-v2.1' or data['entry_phases'][k]==digest(self.approval))
            require(phase_open < self.approval['max_concurrency'], "Phase concurrency exceeded")
            if data['version']=='resource-ledger-v2.1':
                project=effective_project(data)
                require(summary['outstanding_gpu_seconds']+cost<=project.get('maximum_outstanding_gpu_seconds',project['total_gpu_seconds']), 'Project outstanding reservation ceiling exceeded')
                require(proposal['walltime_seconds']<=project.get('maximum_single_allocation_seconds',proposal['walltime_seconds']), 'Project allocation duration exceeded')
            require(cost <= summary["remaining_gpu_seconds"], "Project GPU budget exceeded")
            require(cost <= summary["phase_remaining_gpu_seconds"], "Phase GPU budget exceeded")
            for field in COUNTERS:
                require(summary["workload_consumed_or_reserved"][field] + proposal[field] <= self.approval["limits"][field],
                        f"Cumulative workload overflow: {field}")
            token = "rsrc-" + digest(self.approval["project_id"])[:12] + "-" + key
            data["entries"][key] = {"state": "reserved", "proposal": copy.deepcopy(proposal), "token": token,
                                     "reserved_gpu_seconds": cost, "job_id": None}
            if data['version']=='resource-ledger-v2.1':data['entry_phases'][key]=digest(self.approval)
            self._event(data, "reserve", execution_id=key)
            self._save(data)
            return token

    def check_runtime_claim(self, execution_id, job_id, *, manifest_sha256=None, dependencies=(), now=None, reuse_history=True):
        """Validate historical bytes under lock, then recheck live authority each call.

        Mutation methods deliberately continue to call the uncached _load().
        """
        from schema_study.execution.validated_history import ValidatedHistory
        with self._locked():
            if not hasattr(self, '_runtime_history'):
                self._runtime_history=ValidatedHistory()
            def live(data):
                moment=now or utc_now()
                if reuse_history:self._runtime_history.live_authority_check(moment)
                validate_approval(self.approval, now=moment)
                entry=self._owned_entry(data,execution_id)
                require(entry and entry['state']=='running' and entry.get('runtime_claimed')
                        and str(entry.get('job_id'))==str(job_id), 'Canonical runtime claim unavailable')
                require(not data['blocked'], 'Canonical ledger blocked')
                require(not entry.get('revoked') and not self.approval.get('revoked'), 'Execution revoked')
                if manifest_sha256 is not None:
                    require(entry.get('execution_manifest_sha256')==manifest_sha256, 'Changed execution manifest')
                proposal=entry['proposal']
                require(proposal['identity'] in self.approval['identities'] and proposal['scheduler']==self.approval['scheduler'],
                        'Execution identity or scheduler authority changed')
                require(proposal['gpus']<=self.approval['max_gpus'] and proposal['walltime_seconds']<=self.approval['max_walltime_seconds'],
                        'Reservation exceeds phase limits')
                self._project_execution_check(data,entry['proposal'],moment,whole_allocation=False)
                summary=self._summary(data)
                require(summary['remaining_gpu_seconds']>=0 and summary['phase_remaining_gpu_seconds']>=0,
                        'Resource limit exceeded')
                project=effective_project(data) if data['version']=='resource-ledger-v2.1' else self.approval
                from schema_study.execution.resource_project_amendment import reservation_concurrency_limit
                concurrent_limit=reservation_concurrency_limit(data,proposal,now=moment) if data['version']=='resource-ledger-v2.1' else project['max_concurrency']
                require(summary['open_allocations']<=concurrent_limit, 'Concurrency limit exceeded')
                require(summary['outstanding_gpu_seconds']<=project.get('maximum_outstanding_gpu_seconds',project['total_gpu_seconds']),
                        'Outstanding reservation limit exceeded')
                require(all(v<=self.approval['limits'][k] for k,v in summary['workload_consumed_or_reserved'].items()),
                        'Phase workload limit exceeded')
                require(not project.get('revoked'), 'Project authority revoked')
                return True
            refs=list(dependencies)
            def bound_live(data):
                for ref in refs:
                    if isinstance(ref, dict):
                        require(not Path(ref['path']).is_symlink() and hashlib.sha256(Path(ref['path']).read_bytes()).hexdigest()==ref['sha256'],
                                'Bound runtime dependency changed')
                return live(data)
            if not reuse_history:return bound_live(self._load())
            return self._runtime_history.check(self,bound_live,[x['path'] if isinstance(x,dict) else x for x in refs])

    def _project_execution_check(self, data, proposal, moment, *, whole_allocation):
        if data['version']=='resource-ledger-v2.1':
            from schema_study.execution.resource_phases import validate_project
            validate_project(effective_project(data),self.approval,now=moment)
            if whole_allocation:
                require(timestamp(moment)+proposal['walltime_seconds']<=timestamp(effective_project(data)['valid_until']),
                        'Allocation exceeds project approval lifetime')

    def begin_submission(self, execution_id, snapshot, *, now=None):
        validate_approval(self.approval, now=now)
        with self._locked():
            data = self._load()
            self._reconcile(data, snapshot, timestamp(now or utc_now()))
            self._save(data)
            require(not data["blocked"], "Unresolved scheduler state")
            entry = self._owned_entry(data, execution_id)
            require(entry is not None and entry["state"] == "reserved", "Submission attempt already issued or absent")
            validate_proposal(self.approval, entry["proposal"], now=now)
            self._project_execution_check(data, entry["proposal"], now or utc_now(), whole_allocation=True)
            require(entry.get("execution_manifest_sha256"), "Stage 4C execution manifest has not been bound")
            entry["state"] = "submitting"
            self._event(data, "submission_intent", execution_id=execution_id)
            self._save(data)
            return {"token": entry["token"], "proposal": copy.deepcopy(entry["proposal"])}

    def bind_execution_manifest(self, execution_id, path):
        """Bind C's exact on-disk manifest after reservation, before intent.

        This avoids a circular digest: the manifest may contain the reservation
        identity, then its immutable bytes are attached to that reservation.
        Full model/asset checks remain C's responsibility before model loading.
        """
        raw = Path(path).read_bytes()
        manifest = json.loads(raw)
        manifest_hash = hashlib.sha256(raw).hexdigest()
        with self._locked():
            data = self._load()
            entry = self._owned_entry(data, execution_id)
            require(entry is not None and entry["state"] == "reserved", "Manifest must bind before submission")
            p = entry["proposal"]
            require(manifest.get("contract") == "bp1-execution/v1", "Unknown Stage 4C contract")
            if p.get('planned_continuation'):
                require(manifest.get('planned_continuation')==p['planned_continuation'] and
                        manifest.get('formal_conditions')==self.approval['formal_conditions'],
                        'Continuation submission binding differs')
            require(manifest.get("execution_id") == execution_id and manifest.get("reservation_id") == entry["token"], "C reservation identity mismatch")
            require(manifest.get("repository_commit") == p["identity"]["repository_commit"], "C commit mismatch")
            require(manifest.get("resource_identity") == p["identity"], "C full runtime identity missing or different")
            require(manifest.get("output_dir") == p["output_destination"], "C output differs")
            require(timestamp(manifest.get("expires_at")) <= timestamp(self.approval["valid_until"]), "C validity exceeds approval")
            if data["version"]=="resource-ledger-v2.1":
                require(timestamp(manifest.get("expires_at"))<=timestamp(effective_project(data)["valid_until"]), "C validity exceeds project approval")
            r, limits = manifest["resources"], manifest["limits"]
            for key in ("account", "partition"):
                require(r.get(key) == p["scheduler"][key], "C scheduler differs")
            for key in ("gpus", "walltime_seconds"):
                require(r.get(key) == p[key], "C allocation differs")
            require(r.get("nodes") == 1 and r.get("tasks") == 1, "C allocation must be single-node/task")
            mapping = {"max_requests": "requests", "max_examples": "training_examples", "max_steps": "training_steps",
                       "max_total_input_tokens": "input_tokens", "max_total_output_tokens": "output_tokens",
                       "max_sequence_tokens": "max_sequence_tokens", "max_new_tokens": "max_output_tokens_per_request"}
            for c_key, d_key in mapping.items():
                expected = p[d_key] + (p["target_tokens"] if c_key == "max_total_input_tokens" and p["training_examples"] else 0)
                require(limits.get(c_key) == expected, "C workload bound differs: " + c_key)
            require(not entry.get("execution_manifest_sha256") or entry["execution_manifest_sha256"] == manifest_hash, "Cannot replace a bound manifest")
            entry["execution_manifest_sha256"] = manifest_hash
            entry["execution_expires_at"] = manifest["expires_at"]
            self._event(data, "bind_execution_manifest", execution_id=execution_id, sha256=manifest_hash)
            self._save(data)
            return manifest_hash

    @contextmanager
    def claim_existing_reservation(self, execution_id, manifest_sha256, job_id, snapshot, *, now=None):
        """Stage 4C runtime context. It never releases budget on exit/error."""
        validate_approval(self.approval, now=now)
        with self._locked():
            data = self._load()
            self._reconcile(data, snapshot, timestamp(now or utc_now()))
            self._save(data)
            require(not data["blocked"], "Unresolved accounting state")
            entry = self._owned_entry(data, execution_id)
            require(entry is not None and entry["state"] == "running" and entry["job_id"] == job_id, "Existing running reservation required")
            require(entry.get("execution_manifest_sha256") == manifest_sha256, "Execution manifest changed")
            require(timestamp(now or utc_now()) < timestamp(entry.get("execution_expires_at")), "Execution grant expired")
            self._project_execution_check(data, entry["proposal"], now or utc_now(), whole_allocation=False)
            require(not entry.get("runtime_claimed"), "Runtime already started; no automatic restart")
            entry["runtime_claimed"] = True
            self._event(data, "runtime_claim", execution_id=execution_id, job_id=job_id)
            self._save(data)
        yield

    def bind_job(self, execution_id, job_id):
        require(isinstance(job_id, str) and job_id.isdigit(), "Invalid Slurm job ID")
        with self._locked():
            data = self._load()
            entry = self._owned_entry(data, execution_id)
            require(entry is not None and entry["state"] == "submitting", "No outstanding submission intent")
            require(entry.get("job_id") in (None, job_id), "Uncertain job identity")
            require(not any(e.get("job_id") == job_id for k, e in data["entries"].items() if k != execution_id), "Job already recorded")
            entry.update(job_id=job_id, state="pending")
            self._event(data, "bind_job", execution_id=execution_id, job_id=job_id)
            self._save(data)

    def release_unsubmitted(self, execution_id):
        with self._locked():
            data = self._load()
            entry = self._owned_entry(data, execution_id)
            require(entry is not None and entry["state"] == "reserved", "Cannot release a possibly submitted allocation")
            entry["state"] = "released"
            self._event(data, "release_unsubmitted", execution_id=execution_id)
            self._save(data)

    def record_accepted(self, execution_id, receipts):
        """C supplies verified artifact hashes; scientific validity belongs to A.

        A failed/cancelled allocation may still have complete, valid atomic units.
        No outputs are deleted and a receipt can never silently replace another.
        """
        with self._locked():
            data = self._load()
            entry = self._owned_entry(data, execution_id)
            require(entry is not None and entry["state"] == "settled", "Accounting must be reconciled first")
            require(set(receipts) <= set(entry["proposal"]["unit_ids"]), "Receipt outside allocation")
            _, original_workload = self._entry_context(data, execution_id)
            known = {u["unit_id"]: u for u in original_workload["units"]}
            for key, receipt in receipts.items():
                require(receipt.get("accepted") is True and receipt.get("unit_sha256") == digest(known[key]), "Wrong scientific receipt identity")
                require(re.fullmatch(r"[0-9a-f]{64}", receipt.get("artifact_sha256", "")) is not None, "Missing artifact digest")
                require(key not in data["receipts"] or data["receipts"][key] == receipt, "Cannot replace accepted output")
                data["receipts"][key] = receipt
            self._event(data, "accepted_units", execution_id=execution_id, unit_ids=sorted(receipts))
            self._save(data)
