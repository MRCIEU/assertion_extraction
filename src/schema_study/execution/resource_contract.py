"""Versioned resource approval; pure validation, never scheduler submission."""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from schema_study.legacy.batch_plan import prompt_sha256


class ResourceError(ValueError):
    """Missing, inconsistent or unauthorised execution evidence."""


def require(condition, message):
    if not condition:
        raise ResourceError(message)


def digest(value):
    return prompt_sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False))


def integer(value, name, minimum=0):
    require(type(value) is int and value >= minimum, f"Invalid {name}")
    return value


def timestamp(value):
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        require(parsed.tzinfo is not None, "Timestamp needs a timezone")
        return parsed.timestamp()
    except (TypeError, AttributeError, ValueError) as exc:
        raise ResourceError("Invalid timestamp") from exc


def utc_now():
    return datetime.now(timezone.utc).isoformat()


COUNTERS = ("requests", "input_tokens", "output_tokens", "training_steps", "training_examples", "target_tokens")
PER_ITEM = ("max_input_tokens_per_request", "max_output_tokens_per_request", "max_sequence_tokens")
IDENTITY_FIELDS = (
    "repository_commit", "model", "adapter", "tokenizer", "environment", "backend",
    "dataset_version", "entity_schema", "predicate_schema", "prompt", "decoding", "seed",
)


def validate_approval(approval, *, now=None, executable=True):
    require(isinstance(approval, dict), "Missing approval")
    require(approval.get("version") == "resource-approval-v1", "Unknown approval version")
    for key in ("approval_id", "project_id", "budget_id", "authority", "statement", "validity_scope"):
        require(isinstance(approval.get(key), str) and bool(approval[key].strip()), f"Missing {key}")
    require(integer(approval.get("max_concurrency"), "max concurrency", 1) <= 4, "Concurrency exceeds supported bound")
    cpu = approval.get("synthetic_cpu_only") is True
    require(integer(approval.get("max_gpus"), "max GPUs") == (0 if cpu else 1), "GPU scope mismatch")
    if cpu:
        require(approval.get("validity_scope") == "synthetic-cpu-transaction-only", "CPU scope must be synthetic")
        require(approval.get("total_gpu_seconds") == 0, "CPU transaction cannot carry a GPU budget")
        require(approval.get("max_walltime_seconds", 601) <= 600, "CPU transaction exceeds ten minutes")
    require(approval.get("automatic_retry") is False and approval.get("automatic_requeue") is False,
            "Automatic retry/requeue prohibited")
    for key in ("ledger_path", "output_root"):
        require(isinstance(approval.get(key), str) and Path(approval[key]).is_absolute(), f"Missing absolute {key}")
    for key in ("total_gpu_seconds", "max_walltime_seconds"):
        integer(approval.get(key), key, 0 if cpu and key == "total_gpu_seconds" else 1)
    limits = approval.get("limits", {})
    for key in COUNTERS:
        integer(limits.get(key), key)
    for key in PER_ITEM:
        integer(limits.get(key), key, 0 if approval.get("workload_scope") == "cuda_diagnostic" else 1)
    identities = approval.get("identities")
    require(isinstance(identities, list) and identities, "Missing approved identities")
    for identity in identities:
        require(all(identity.get(key) is not None for key in IDENTITY_FIELDS), "Incomplete execution identity")
        require(re.fullmatch(r"[a-f0-9]{40}", identity["repository_commit"]) is not None, "Commit must be exact")
        for key in IDENTITY_FIELDS:
            require(identity[key] != "", f"Empty identity: {key}")
    require(len({digest(i) for i in identities}) == len(identities), "Duplicate identities")
    conditions = approval.get("conditions")
    require(isinstance(conditions, list) and conditions, "Missing exact conditions")
    for condition in conditions:
        require(set(condition) == {"dataset", "split", "entity", "predicate", "setting"}, "Condition shape mismatch")
        require(all(isinstance(v, str) and v for v in condition.values()), "Empty condition")
        require(condition["setting"] in {"zero_shot", "sft_eval", "sft_train"} or
                (approval.get("workload_scope") == "cuda_diagnostic" and condition == {"dataset":"infrastructure","split":"diagnostic","entity":"none","predicate":"none","setting":"cuda_diagnostic"}), "Unsupported setting")
    require(len({digest(c) for c in conditions}) == len(conditions), "Duplicate conditions")
    if cpu:
        require(all(c["dataset"] == "synthetic" for c in conditions), "Research data forbidden in CPU transaction")
    require(re.fullmatch(r"[a-f0-9]{64}", approval.get("matrix_sha256", "")) is not None, "Missing matrix digest")
    scheduler = approval.get("scheduler", {})
    for key in ("cluster", "account", "partition", "profile_sha256"):
        require(isinstance(scheduler.get(key), str) and scheduler[key], f"Missing scheduler {key}")
    start, end = timestamp(approval.get("valid_from")), timestamp(approval.get("valid_until"))
    require(end > start, "Invalid validity interval")
    if executable:
        require(approval.get("state") == "approved", "Approval is non-executable")
        moment = timestamp(now or utc_now())
        require(start <= moment < end, "Approval is not active or has expired")
    return digest(approval)


def validate_proposal(approval, proposal, *, now=None):
    validate_approval(approval, now=now)
    require(proposal.get("matrix_sha256") == approval["matrix_sha256"], "Wrong matrix")
    require(proposal.get("identity") in approval["identities"], "Unapproved execution identity")
    conditions = proposal.get("conditions")
    require(isinstance(conditions, list) and conditions and all(c in approval["conditions"] for c in conditions),
            "Unapproved condition")
    require(len({digest(c) for c in conditions}) == len(conditions), "Duplicate condition")
    require(proposal.get("scheduler") == approval["scheduler"], "Wrong scheduler profile")
    require(integer(proposal.get("gpus"), "proposal GPUs") == (0 if approval.get("synthetic_cpu_only") is True else 1), "Proposal GPU scope mismatch")
    wall = integer(proposal.get("walltime_seconds"), "walltime", 1)
    require(wall <= approval["max_walltime_seconds"], "Walltime overflow")
    require(timestamp(now or utc_now()) + wall <= timestamp(approval["valid_until"]), "Allocation would exceed approval validity")
    for key in COUNTERS:
        integer(proposal.get(key), key)
        require(proposal[key] <= approval["limits"][key], f"Workload overflow: {key}")
    for key in PER_ITEM:
        integer(proposal.get(key), key)
        require(proposal[key] <= approval["limits"][key], f"Token overflow: {key}")
    units = proposal.get("unit_ids")
    require(isinstance(units, list) and units and all(isinstance(u, str) and u for u in units), "Missing work identities")
    require(len(set(units)) == len(units), "Duplicate work identity")
    if proposal.get("kind") == "cuda_diagnostic":
        require(approval.get("workload_scope") == "cuda_diagnostic", "Independent diagnostic approval required")
        require(approval.get("phase_authorisation") == "explicit_new_execution_phase"
                and re.fullmatch(r"[a-f0-9]{64}", approval.get("project_approval_sha256", "")) is not None,
                "Diagnostic requires an explicit v2.1 project and phase grant")
        require(approval["total_gpu_seconds"] == 120 and approval["max_walltime_seconds"] == 120,
                "Diagnostic phase ceiling must be 120 GPU-seconds")
        require(all(approval["limits"][k] == 0 for k in COUNTERS+PER_ITEM), "Diagnostic phase must forbid scientific work")
        require(approval.get("execution_attempts") == [{"attempt_id": proposal.get("attempt_id"),
                "execution_id": proposal.get("execution_id"), "retry_of": []}]
                and isinstance(proposal.get("attempt_id"), str) and bool(proposal["attempt_id"])
                and proposal.get("retry_of") == [], "One exact diagnostic attempt required")
        require(approval.get("diagnostic_confirmation",{}).get("confirmed") is True
                and bool(approval["diagnostic_confirmation"].get("evidence")), "Explicit diagnostic confirmation absent")
        require(all(proposal[k]==0 for k in COUNTERS+PER_ITEM), "Diagnostic must have zero scientific workload")
        require(wall<=120 and len(units)==1 and not proposal.get("depends_on"), "Diagnostic allocation scope differs")
        require(proposal["identity"]["model"]==proposal["identity"]["adapter"]==proposal["identity"]["tokenizer"]=="none", "Model forbidden in diagnostic")
    else:
        require(approval.get("workload_scope") != "cuda_diagnostic", "Diagnostic grant cannot authorise science")
        require(proposal["requests"] + proposal["training_examples"] > 0, "Empty workload")
    root = Path(approval["output_root"]).resolve()
    output = Path(proposal.get("output_destination", "")).resolve()
    require(output != root and root in output.parents, "Output must be inside approved root")
    require(proposal.get("execution_id") == digest({k: v for k, v in proposal.items() if k != "execution_id"}),
            "Execution identity mismatch")
    return proposal["gpus"] * wall


def bind_workload(approval, proposal, workload):
    """Recompute limits from the frozen matrix: caller-supplied counts are not trusted."""
    require(isinstance(workload, dict) and digest(workload) == approval["matrix_sha256"], "Frozen workload absent or changed")
    known = {u["unit_id"]: u for u in workload["units"]}
    require(len(known) == len(workload["units"]), "Duplicate frozen work unit")
    require(set(proposal["unit_ids"]) <= set(known), "Work unit outside approved matrix")
    units = [known[k] for k in proposal["unit_ids"]]
    require(len({u["kind"] for u in units}) == 1, "Training and inference require separate bounded allocations")
    preceding = set()
    for unit in units:
        require(not (set(unit["depends_on"]) & set(proposal["unit_ids"])) - preceding, "Internal work dependencies out of order")
        preceding.add(unit["unit_id"])
    if proposal.get("kind") == "cuda_diagnostic" or approval.get("workload_scope") == "cuda_diagnostic":
        require(all(u["kind"] == "cuda_diagnostic" and u.get("items") == [] for u in units), "Diagnostic work must be empty")
    require(all(u["identity"] == proposal["identity"] for u in units), "Work identity differs from approval")
    require({digest(c) for c in proposal["conditions"]} == {digest(c) for u in units for c in u["conditions"]}, "Work conditions differ")
    for field in COUNTERS:
        require(proposal[field] == sum(u[field] for u in units), f"Incorrect workload count: {field}")
    for field in PER_ITEM:
        require(proposal[field] == max(u[field] for u in units), f"Incorrect per-item bound: {field}")
    expected_dependencies = {d for u in units for d in u["depends_on"]} - set(proposal["unit_ids"])
    require(set(proposal.get("depends_on", [])) == expected_dependencies, "Work dependencies changed")


def validate_profile(approval, profile):
    require(digest(profile) == approval["scheduler"]["profile_sha256"], "Unverified scheduler profile")
    require(profile.get("verified") is True and bool(profile.get("evidence_id")), "Scheduler evidence missing")
    probe = approval.get("synthetic_cpu_only") is True and profile.get("synthetic_capability_probe") is True
    require(profile.get("ledger_locking_verified") is True or probe, "Shared filesystem locking unverified")
    locking = profile.get("ledger_locking", {})
    require(locking.get("protocol") == "posix-lockf-v1", "Unverified ledger locking protocol")
    require(Path(locking.get("directory", "")).is_absolute()
            and Path(locking["directory"]).resolve() == Path(approval["ledger_path"]).resolve().parent,
            "Ledger outside verified lock directory")
    require(re.fullmatch(r"[a-f0-9]{64}", locking.get("evidence_sha256", "")) is not None or probe,
            "Missing cross-node lock evidence identity")
    for key in ("cluster", "account", "partition"):
        require(profile.get(key) == approval["scheduler"][key], f"Scheduler {key} mismatch")
    require(profile.get("ledger_path") == approval["ledger_path"], "All sessions must share one ledger")
    require(profile.get("gpu_tres_key") == "gres/gpu", "Unsupported GPU accounting representation")
    probe = approval.get("synthetic_cpu_only") is True and profile.get("synthetic_capability_probe") is True
    require(profile.get("comment_query_verified") is True or probe, "Submission-token recovery unverified")


def assert_runtime_allocation(proposal, actual):
    """Called by Stage 4C before any model import, alongside its offline asset gate."""
    for key in ("gpus", "walltime_seconds"):
        require(actual.get(key) == proposal[key], f"Allocated {key} mismatch")
    for key in ("cluster", "account", "partition"):
        require(actual.get(key) == proposal["scheduler"][key], f"Allocated {key} mismatch")
    require(actual.get("identity") == proposal["identity"], "Runtime identity mismatch")
