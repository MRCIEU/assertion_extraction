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

from schema_study.resource_contract import (COUNTERS, ResourceError, bind_workload, digest, require, timestamp,
                                           utc_now, validate_approval, validate_profile, validate_proposal)
from schema_study.slurm_accounting import allocated_cost
from schema_study.ledger_lock import ledger_lock, PROTOCOL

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

    def _load(self):
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError) as exc:
            raise ResourceError("Ledger missing/unreadable; do not recreate or submit") from exc
        require(data.get("version") == "resource-ledger-v2" and data.get("locking_protocol") == PROTOCOL,
                "Invalid ledger version/protocol; explicit migration required")
        require(data.get("approval_sha256") == digest(self.approval), "Approval changed; explicit migration required")
        require(data.get("project_id") == self.approval["project_id"] and data.get("budget_id") == self.approval["budget_id"],
                "Wrong project budget")
        require(isinstance(data.get("entries"), dict) and isinstance(data.get("events"), list), "Corrupt ledger")
        for key, entry in data["entries"].items():
            require(key == entry["proposal"]["execution_id"], "Corrupt execution identity")
            require(key == digest({k: v for k, v in entry["proposal"].items() if k != "execution_id"}), "Corrupt proposal digest")
            if entry["proposal"]["matrix_sha256"] == self.approval["matrix_sha256"]:
                bind_workload(self.approval, entry["proposal"], self.workload)
            else:
                historical = data.get("historical_contexts", {}).get(entry["proposal"]["matrix_sha256"])
                require(historical is not None and key in historical["proposal_hashes"], "Missing historical grant binding")
                require(digest(entry["proposal"]) == historical["proposal_hashes"][key], "Historical proposal changed")
                require(digest(historical["approval"]) == historical["approval_sha256"], "Historical approval changed")
                bind_workload(historical["approval"], entry["proposal"], historical["workload"])
            require(entry["state"] in OPEN | {"settled", "released"}, "Unknown ledger state")
            require(entry["reserved_gpu_seconds"] == entry["proposal"]["gpus"] * entry["proposal"]["walltime_seconds"],
                    "Corrupt reservation")
            if entry["state"] == "settled":
                require(type(entry.get("actual_gpu_seconds")) is int and entry["actual_gpu_seconds"] >= 0, "Missing settled usage")
        return data

    @staticmethod
    def _event(data, kind, **values):
        data["events"].append({"at": utc_now(), "kind": kind, **values})

    def initialize(self, *, now=None):
        validate_approval(self.approval, now=now)
        require(self.approval.get("diagnostic_only") is not True, "Diagnostic must amend the existing canonical ledger")
        with self._locked():
            require(not self.path.exists(), "Ledger already exists; never reset project usage")
            self._save({"version": "resource-ledger-v2", "locking_protocol": PROTOCOL, "project_id": self.approval["project_id"],
                        "budget_id": self.approval["budget_id"], "approval_sha256": digest(self.approval),
                        "created_at": now or utc_now(), "entries": {}, "receipts": {}, "events": [], "blocked": []})

    def append_diagnostic_grant(self, approval, profile, workload, snapshot, *, now=None):
        """Explicit approved amendment, preserving all prior entries and accounting.

        The new grant is diagnostic-only and adds exactly 120 GPU-seconds. It
        cannot reuse the unspent scientific permission. Never invoked by prep.
        """
        validate_approval(approval, now=now)
        validate_profile(approval, profile)
        require(approval.get("diagnostic_only") is True and approval.get("additional_approved_gpu_seconds")==120,
                "Separate diagnostic grant required")
        require(approval.get("diagnostic_confirmation",{}).get("confirmed") is True
                and approval["diagnostic_confirmation"].get("evidence"), "Diagnostic confirmation missing")
        require(approval.get("prior_approval_sha256")==digest(self.approval), "Amendment parent differs")
        for key in ("project_id","budget_id","ledger_path","max_concurrency"):
            require(approval[key]==self.approval[key], "Canonical resource scope changed")
        for key in ("cluster","account","partition"):
            require(approval["scheduler"][key]==self.approval["scheduler"][key], "Scheduler scope changed")
        require(approval["total_gpu_seconds"]==self.approval["total_gpu_seconds"]+120, "Incorrect additive budget")
        require(approval["limits"]==self.approval["limits"], "Historical counters must remain intact")
        require(approval["max_walltime_seconds"]==120, "Diagnostic walltime exceeds bound")
        require(digest(workload)==approval["matrix_sha256"] and len(workload["units"])==1
                and workload["units"][0]["kind"]=="cuda_diagnostic", "Diagnostic-only matrix required")
        unit=workload["units"][0]
        require(all(unit[k]==0 for k in COUNTERS) and unit["identity"]["model"]=="none", "Scientific work in diagnostic")
        with self._locked():
            data=self._load()
            self._reconcile(data,snapshot,timestamp(now or utc_now()))
            require(not data["blocked"] and self._summary(data)["open_allocations"]==0, "Unsettled historical allocations")
            require("historical_contexts" not in data, "Only one diagnostic amendment is supported")
            data["historical_contexts"]={self.approval["matrix_sha256"]:{
                "approval":copy.deepcopy(self.approval),"approval_sha256":digest(self.approval),
                "workload":copy.deepcopy(self.workload),
                "proposal_hashes":{k:digest(e["proposal"]) for k,e in data["entries"].items()}}}
            data["approval_sha256"]=digest(approval)
            self._event(data,"explicit_diagnostic_grant",prior_approval_sha256=digest(self.approval),
                        approval_sha256=digest(approval),additional_gpu_seconds=120)
            self._save(data)
        return ResourceLedger(self.path,approval,profile,workload)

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
            if any(r.get(k) != self.approval["scheduler"][k] for r in queue + records for k in ("cluster", "account", "partition")):
                issues.append("Scheduler scope mismatch: " + execution_id)
                continue
            record = records[0] if records else None
            if record:
                entry["accounting"] = record
                if (0 if self.approval.get("synthetic_cpu_only") is True and record["requested_gpus"] is None else record["requested_gpus"]) != entry["proposal"]["gpus"]:
                    issues.append("Requested GPU mismatch: " + execution_id)
                if record["allocated_gpus"] not in (None, 0, entry["proposal"]["gpus"]):
                    issues.append("Allocated GPU mismatch: " + execution_id)
                try:
                    cost = allocated_cost(record, now=now, synthetic_cpu_only=self.approval.get("synthetic_cpu_only") is True)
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
        entries = list(data["entries"].values())
        completed = sum(e.get("actual_gpu_seconds", 0) for e in entries if e["state"] == "settled")
        reserved = sum(e["reserved_gpu_seconds"] for e in entries if e["state"] in OPEN)
        counts = {key: sum(e["proposal"][key] for e in entries if e["state"] != "released") for key in COUNTERS}
        return {"completed_gpu_seconds": completed, "outstanding_gpu_seconds": reserved,
                "remaining_gpu_seconds": self.approval["total_gpu_seconds"] - completed - reserved,
                "completed_gpu_hours": completed / 3600, "outstanding_gpu_hours": reserved / 3600,
                "open_allocations": sum(e["state"] in OPEN for e in entries), "workload_consumed_or_reserved": counts,
                "states": {state: sum(e["state"] == state for e in entries) for state in sorted(OPEN | {"settled", "released"})},
                "blocked": data["blocked"]}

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
            claimed = {u for e in data["entries"].values() if e["state"] != "released" for u in e["proposal"]["unit_ids"]}
            require(not claimed.intersection(proposal["unit_ids"]), "Work already claimed; retries need separate explicit approval")
            summary = self._summary(data)
            require(summary["open_allocations"] < self.approval["max_concurrency"], "Project concurrency exceeded")
            require(cost <= summary["remaining_gpu_seconds"], "Project GPU budget exceeded")
            for field in COUNTERS:
                require(summary["workload_consumed_or_reserved"][field] + proposal[field] <= self.approval["limits"][field],
                        f"Cumulative workload overflow: {field}")
            token = "rsrc-" + digest(self.approval["project_id"])[:12] + "-" + key
            data["entries"][key] = {"state": "reserved", "proposal": copy.deepcopy(proposal), "token": token,
                                     "reserved_gpu_seconds": cost, "job_id": None}
            self._event(data, "reserve", execution_id=key)
            self._save(data)
            return token

    def begin_submission(self, execution_id, snapshot, *, now=None):
        validate_approval(self.approval, now=now)
        with self._locked():
            data = self._load()
            self._reconcile(data, snapshot, timestamp(now or utc_now()))
            self._save(data)
            require(not data["blocked"], "Unresolved scheduler state")
            entry = data["entries"].get(execution_id)
            require(entry is not None and entry["state"] == "reserved", "Submission attempt already issued or absent")
            validate_proposal(self.approval, entry["proposal"], now=now)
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
            entry = data["entries"].get(execution_id)
            require(entry is not None and entry["state"] == "reserved", "Manifest must bind before submission")
            p = entry["proposal"]
            require(manifest.get("contract") == "bp1-execution/v1", "Unknown Stage 4C contract")
            require(manifest.get("execution_id") == execution_id and manifest.get("reservation_id") == entry["token"], "C reservation identity mismatch")
            require(manifest.get("repository_commit") == p["identity"]["repository_commit"], "C commit mismatch")
            require(manifest.get("resource_identity") == p["identity"], "C full runtime identity missing or different")
            require(manifest.get("output_dir") == p["output_destination"], "C output differs")
            require(timestamp(manifest.get("expires_at")) <= timestamp(self.approval["valid_until"]), "C validity exceeds approval")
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
            entry = data["entries"].get(execution_id)
            require(entry is not None and entry["state"] == "running" and entry["job_id"] == job_id, "Existing running reservation required")
            require(entry.get("execution_manifest_sha256") == manifest_sha256, "Execution manifest changed")
            require(timestamp(now or utc_now()) < timestamp(entry.get("execution_expires_at")), "Execution grant expired")
            require(not entry.get("runtime_claimed"), "Runtime already started; no automatic restart")
            entry["runtime_claimed"] = True
            self._event(data, "runtime_claim", execution_id=execution_id, job_id=job_id)
            self._save(data)
        yield

    def bind_job(self, execution_id, job_id):
        require(isinstance(job_id, str) and job_id.isdigit(), "Invalid Slurm job ID")
        with self._locked():
            data = self._load()
            entry = data["entries"].get(execution_id)
            require(entry is not None and entry["state"] == "submitting", "No outstanding submission intent")
            require(entry.get("job_id") in (None, job_id), "Uncertain job identity")
            require(not any(e.get("job_id") == job_id for k, e in data["entries"].items() if k != execution_id), "Job already recorded")
            entry.update(job_id=job_id, state="pending")
            self._event(data, "bind_job", execution_id=execution_id, job_id=job_id)
            self._save(data)

    def release_unsubmitted(self, execution_id):
        with self._locked():
            data = self._load()
            entry = data["entries"].get(execution_id)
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
            entry = data["entries"].get(execution_id)
            require(entry is not None and entry["state"] == "settled", "Accounting must be reconciled first")
            require(set(receipts) <= set(entry["proposal"]["unit_ids"]), "Receipt outside allocation")
            known = {u["unit_id"]: u for u in self.workload["units"]}
            for key, receipt in receipts.items():
                require(receipt.get("accepted") is True and receipt.get("unit_sha256") == digest(known[key]), "Wrong scientific receipt identity")
                require(re.fullmatch(r"[0-9a-f]{64}", receipt.get("artifact_sha256", "")) is not None, "Missing artifact digest")
                require(key not in data["receipts"] or data["receipts"][key] == receipt, "Cannot replace accepted output")
                data["receipts"][key] = receipt
            self._event(data, "accepted_units", execution_id=execution_id, unit_ids=sorted(receipts))
            self._save(data)
