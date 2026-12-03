"""Model-free allocation contracts for the isolated Stage 4C programme.

No submission, reservation, accounting or retry implementation lives here.
Private profiles and manifests are supplied outside Git by the owning stages.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess

MODES = {"cpu_prepare", "inference_smoke", "inference", "lora_smoke", "lora", "cuda_diagnostic"}
REFS = ("task", "model", "tokenizer", "environment", "approval")


class ExecutionBlocked(ValueError):
    """A required execution fact is absent, incompatible or unapproved."""


def require(condition, message):
    if not condition:
        raise ExecutionBlocked(message)


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def positive(value):
    return type(value) is int and value > 0


def manifest_check(plan: dict, *, execute=False):
    require(plan.get("contract") == "bp1-execution/v1", "Unknown execution contract")
    require(plan.get("mode") in MODES, "Unknown workload mode")
    require(type(plan.get("executable")) is bool, "Explicit execution state required")
    if execute:
        require(plan["executable"] is True and plan.get("synthetic") is False, "Execution is disabled")
        require(Path(plan.get("git_executable", "")).is_absolute(), "Explicit Git executable required")
        require(re.fullmatch(r"[0-9a-f]{40}", plan.get("repository_commit", "")), "Pinned commit required")
        require(plan.get("reservation_id") and plan.get("execution_id"), "Stage 4D identities required")
        expiry = dt.datetime.fromisoformat(plan["expires_at"])
        require(expiry.tzinfo is not None and expiry > dt.datetime.now(dt.timezone.utc), "Approval expired")
    resource = plan["resources"]
    cpu = plan["mode"] == "cpu_prepare"
    require(all(type(resource.get(k)) is int for k in ("gpus", "nodes", "tasks")), "Integer allocation counts required")
    require(resource.get("gpus") == (0 if cpu else 1), "Only single-GPU execution is supported")
    require(resource.get("nodes") == 1 and resource.get("tasks") == 1, "One node and one task required")
    for key in ("cpus", "memory_mib", "walltime_seconds"):
        require(positive(resource.get(key)), "Invalid resource bound: " + key)
    if execute:
        require(all(resource[k] != "UNSET" for k in ("account", "partition", "qos")), "Private verified scheduler profile required")
    require(resource["walltime_seconds"] % 60 == 0, "Walltime must be whole minutes")
    for key in ("account", "partition", "qos"):
        require(re.fullmatch(r"[A-Za-z0-9_.-]+", resource.get(key, "")), "Explicit profile field required: " + key)
    if not cpu:
        require(re.fullmatch(r"gpu:[A-Za-z0-9_.-]+:1", resource.get("gres", "")), "Typed single-GPU GRES required")
        require(positive(resource.get("min_gpu_memory_mib")), "GPU memory floor required")
        require(resource.get("gpu_name_pattern"), "GPU model constraint required")
    limits = plan["limits"]
    for key in ("max_requests", "max_examples", "max_steps", "max_sequence_tokens", "max_new_tokens", "max_total_input_tokens", "max_total_output_tokens", "micro_batch_size"):
        require(type(limits.get(key)) is int and limits[key] >= 0, "Missing or invalid workload bound: " + key)
    if not cpu and plan["mode"] != "cuda_diagnostic":
        require(limits["max_sequence_tokens"] > 0 and limits["max_total_input_tokens"] > 0, "Token limits required")
        require(limits["micro_batch_size"] > 0, "Micro-batch required")
    if plan["mode"] == "cuda_diagnostic":
        require(all(v==0 for v in limits.values()), "Diagnostic scientific counters must be zero")
        require(resource["walltime_seconds"]<=120 and resource["cpus"]==4 and resource["memory_mib"]==32768,
                "Diagnostic resource ceiling changed")
        require(resource["gres"]=="gpu:rtx_3090:1", "Diagnostic GPU type changed")
    if plan["mode"].startswith("inference"):
        require(limits["max_requests"] > 0 and limits["max_new_tokens"] > 0, "Inference bounds required")
        builds = limits.get("prefix_build_requests", 0)
        require(type(builds) is int and 0 <= builds < limits["max_requests"], "Invalid explicit prefix-build count")
        if builds:
            require(plan.get("production_contract") == "production-wave-v1", "Prefix builds require the bounded production contract")
        require(limits["max_total_output_tokens"] >= (limits["max_requests"]-builds) * limits["max_new_tokens"], "Worst-case output must fit token bound")
        require(limits["max_steps"] == limits["max_examples"] == 0, "Training forbidden in inference")
    if plan["mode"].startswith("lora"):
        require(limits["max_steps"] > 0 and limits["max_examples"] > 0, "Training bounds required")
        require(limits["max_requests"] == limits["max_total_output_tokens"] == 0, "Generation forbidden in training")
        require(16 % limits["micro_batch_size"] == 0, "Effective batch must be 16")
        require(limits["max_examples"] >= limits["max_steps"] * 16, "Bound all training presentations")
    return plan


def slurm_fields(text: str) -> dict:
    return dict(re.findall(r"([A-Za-z][A-Za-z0-9_]*)=([^\s]+)", text))


def time_seconds(value: str) -> int:
    require(value not in {"UNLIMITED", "NOT_SET", ""}, "Finite allocation time required")
    day, _, clock = value.rpartition("-")
    items = list(map(int, clock.split(":")))
    require(len(items) in {2, 3}, "Unsupported Slurm time")
    if len(items) == 2:
        items.insert(0, 0)
    return int(day or 0) * 86400 + items[0] * 3600 + items[1] * 60 + items[2]


def memory_mib(value: str) -> int:
    match = re.fullmatch(r"([0-9.]+)([KMGT]?)", value)
    require(match is not None, "Unsupported memory units")
    return math.ceil(float(match[1]) * {"": 1, "K": 1/1024, "M": 1, "G": 1024, "T": 1024**2}[match[2]])


def scheduler_allocation_check(plan: dict, job: dict, env: dict):
    """Check scheduler allocation and CUDA-visible devices, not node inventory."""
    r = plan["resources"]
    require(re.fullmatch(r"[0-9]+", env.get("SLURM_JOB_ID", "")), "Slurm batch job required")
    require(job.get("JobId") == env["SLURM_JOB_ID"] and job.get("JobState") == "RUNNING", "Wrong or inactive job")
    require(job.get("UserId", "").endswith("(" + str(os.getuid()) + ")"), "Wrong job owner")
    require(not env.get("SLURM_ARRAY_JOB_ID") and job.get("ArrayJobId") is None, "Arrays are unsupported")
    require(env.get("WORLD_SIZE", "1") == "1", "Distributed execution is unsupported")
    for key, expected in {"Account": r["account"], "Partition": r["partition"], "QOS": r["qos"], "NumNodes": "1", "NumTasks": "1", "NumCPUs": str(r["cpus"]), "Requeue": "0", "Restarts": "0", "BatchFlag": "1"}.items():
        require(job.get(key) == expected, "Allocation mismatch: " + key)
    require(time_seconds(job.get("TimeLimit", "")) <= r["walltime_seconds"], "Allocation exceeds time bound")
    tres = dict(item.split("=", 1) for item in job.get("AllocTRES", "").split(",") if "=" in item)
    require(memory_mib(tres.get("mem", "")) <= r["memory_mib"], "Allocation exceeds host memory bound")
    require(int(tres.get("gres/gpu", "0")) == r["gpus"], "Allocated GPU count mismatch")
    if r["gpus"]:
        expected_type = r["gres"].split(":")[1]
        typed = {k[len("gres/gpu:"):]:v for k,v in tres.items() if k.startswith("gres/gpu:")}
        per_node = job.get("TresPerNode", "")
        gpu_nodes = [x for x in per_node.split(",") if x.startswith("gres/gpu")]
        # BP1 reports the generic allocated count and typed request separately.
        # If both representations exist they must agree; actual CUDA identity below
        # is mandatory, so a requested type is never treated as hardware proof.
        if typed:
            require(typed == {expected_type:"1"}, "Conflicting typed allocated GPU evidence")
        if gpu_nodes:
            require(gpu_nodes == ["gres/gpu:"+expected_type+":1"], "Requested typed GPU differs")
        require(bool(typed) or bool(gpu_nodes), "Typed GPU allocation evidence missing")
    return r


def allocation_check(plan: dict, job: dict, env: dict, devices: list[dict]):
    """Both scheduler evidence and actual CUDA identity are mandatory for models."""
    r=scheduler_allocation_check(plan,job,env)
    require(len(devices) == r["gpus"], "CUDA-visible GPU count mismatch")
    if r["gpus"]:
        require(env.get("CUDA_VISIBLE_DEVICES") not in {None,"","-1","NoDevFiles"}, "CUDA visibility must be explicit")
    for device in devices:
        require(re.search(r["gpu_name_pattern"], device["name"], re.IGNORECASE), "GPU model mismatch")
        require(device["memory_mib"] >= r["min_gpu_memory_mib"], "Insufficient GPU memory")
        capability = device.get("compute_capability")
        require(isinstance(capability,(list,tuple)) and len(capability)==2
                and all(type(x) is int and x>=0 for x in capability)
                and capability[0]>=8, "Native BF16 compute capability required")
        require(device["bf16_supported"] is True, "Native BF16 support required")


def file_checks(plan: dict, repository: Path):
    require(repository.is_absolute(), "Absolute repository required")
    head = subprocess.check_output([plan.get("git_executable", "git"), "-C", str(repository), "rev-parse", "HEAD"], text=True).strip()
    require(head == plan["repository_commit"], "Repository commit mismatch")
    status = subprocess.check_output([plan.get("git_executable", "git"), "-C", str(repository), "status", "--porcelain", "--untracked-files=all"], text=True)
    require(not status, "Repository must be clean")
    refs = {}
    for key in REFS:
        ref = plan["manifests"][key]
        path = Path(ref["path"])
        require(path.is_absolute() and path.is_file(), "Missing manifest: " + key)
        require(digest(path) == ref["sha256"], "Manifest fingerprint mismatch: " + key)
        refs[key] = json.loads(path.read_text())
    output = Path(plan["output_dir"])
    require(output.is_absolute() and not output.exists(), "Fresh external output directory required")
    protected = [repository.resolve(), *(Path(plan["manifests"][k]["path"]).resolve().parent for k in REFS)]
    require(all(p not in output.resolve().parents and p != output.resolve() and output.resolve() not in p.parents for p in protected), "Output overlaps protected inputs")
    require(Path(plan["python"]).is_absolute(), "Absolute environment interpreter required")
    return refs


def sbatch_argv(plan: dict, repository: Path, manifest: Path, log_dir: Path):
    """Render configuration only. Caller decides whether a test-only check is allowed.

    Deliberately no API for an actual submission. Stage 4D owns that transaction.
    """
    manifest_check(plan)
    r = plan["resources"]
    require(all(p.is_absolute() for p in (repository, manifest, log_dir)), "Absolute paths required")
    require(repository.resolve() not in log_dir.resolve().parents and repository.resolve() != log_dir.resolve(), "Logs must be outside Git")
    args = ["sbatch", "--test-only", "--nodes=1", "--ntasks=1", "--no-requeue", "--export=NIL", ("--signal=B:USR1@10" if plan["mode"]=="cuda_diagnostic" else "--signal=B:USR1@60"), "--account="+r["account"], "--partition="+r["partition"], "--qos="+r["qos"], "--cpus-per-task="+str(r["cpus"]), "--mem="+str(r["memory_mib"])+"M", "--time="+str(r["walltime_seconds"]//60), "--chdir="+str(repository), "--output="+str(log_dir/"%x-%j.out"), "--error="+str(log_dir/"%x-%j.err")]
    if r["gpus"]:
        args.append("--gres="+r["gres"])
    return args + [str(repository/"scripts/slurm"/("bp1_"+plan["mode"]+".sbatch")), str(manifest), plan["python"]]


def proposed_gpu_hours(plan: dict) -> float:
    """A proposal ceiling, never an accounting or authorisation decision."""
    return plan["resources"]["gpus"] * plan["resources"]["walltime_seconds"] / 3600
