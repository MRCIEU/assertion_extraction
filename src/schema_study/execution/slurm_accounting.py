"""Read-only Slurm adapter. No sbatch, scancel, srun or requeue capability."""
from __future__ import annotations

import os
import re
import subprocess
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation

from schema_study.execution.resource_contract import ResourceError, integer, require, timestamp, utc_now

TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED"}
ACTIVE = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "SUSPENDED", "RESIZING", "REQUEUED", "REQUEUE_FED", "REQUEUE_HOLD", "SIGNALING", "STAGE_OUT", "SPECIAL_EXIT", "STOPPED"}
FIELDS = ("JobIDRaw", "Cluster", "Account", "Partition", "State", "Submit", "Start", "End", "ElapsedRaw", "ReqTRES", "AllocTRES", "Comment", "Restarts")


def tres(value):
    result = {}
    for part in value.split(",") if value else []:
        key, sep, number = part.partition("=")
        require(sep and key not in result, "Malformed TRES")
        result[key] = number
    return result


def gpu_count(resources):
    """Generic and typed GPU TRES overlap; never add both together."""
    keys = [k for k in resources if k == "gres/gpu" or k.startswith("gres/gpu:")]
    counts = {}
    for key in keys:
        require(re.fullmatch(r"[0-9]+", resources[key]) is not None, "Invalid GPU TRES")
        counts[key] = int(resources[key])
    typed = sum(v for k, v in counts.items() if k != "gres/gpu")
    if "gres/gpu" in counts:
        require(not typed or typed == counts["gres/gpu"], "Conflicting GPU TRES")
        return counts["gres/gpu"]
    return typed if keys else None


def _time(value):
    if value in {"", "Unknown", "None", "N/A"}:
        return None
    return timestamp(value + "+00:00")


def parse_sacct(text):
    """Only allocation records; duplicate IDs (including requeues) fail closed."""
    rows = []
    seen = set()
    for line in text.splitlines():
        if not line.strip():
            continue
        cells = line.rstrip("|").split("|")
        require(len(cells) == len(FIELDS), "Incomplete sacct row")
        row = dict(zip(FIELDS, (c.strip() for c in cells)))
        if "." in row["JobIDRaw"]:
            continue
        require(re.fullmatch(r"[0-9]+", row["JobIDRaw"]) is not None, "Arrays/heterogeneous jobs unsupported")
        key = (row["Cluster"], row["JobIDRaw"])
        require(key not in seen, "Duplicate accounting allocation; investigate scheduler history")
        seen.add(key)
        state = row["State"].split()[0]
        require(state in TERMINAL | ACTIVE, "Unknown/truncated scheduler state")
        require(row["ElapsedRaw"].isdigit() and row["Restarts"].isdigit(), "Missing elapsed/restart accounting")
        requested, allocated = tres(row["ReqTRES"]), tres(row["AllocTRES"])
        billing_seconds = None
        if "billing" in allocated:
            try:
                rate = Decimal(allocated["billing"])
                require(rate.is_finite() and rate >= 0, "Invalid billing TRES")
                billing_seconds = str(rate * int(row["ElapsedRaw"]))
            except InvalidOperation as exc:
                raise ResourceError("Invalid billing TRES") from exc
        rows.append({
            "job_id": row["JobIDRaw"], "cluster": row["Cluster"], "account": row["Account"],
            "partition": row["Partition"], "state": state, "token": row["Comment"],
            "submitted_at": _time(row["Submit"]), "start": _time(row["Start"]), "end": _time(row["End"]),
            "elapsed_seconds": int(row["ElapsedRaw"]), "restarts": int(row["Restarts"]),
            "requested_tres": requested, "allocated_tres": allocated,
            "allocated_gpus": gpu_count(allocated), "requested_gpus": gpu_count(requested),
            "billing_tres": allocated.get("billing"),
            "billing_tres_seconds": billing_seconds,
        })
    return rows


def parse_squeue(text, cluster):
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        cells = [c.strip() for c in line.split("|")]
        require(len(cells) == 6, "Incomplete squeue row")
        job, state, token, account, partition, gres = cells
        require(re.fullmatch(r"[0-9]+", job) is not None, "Untracked array/heterogeneous job requires review")
        require(state in ACTIVE, "Unknown live scheduler state")
        rows.append({"job_id": job, "cluster": cluster, "state": state, "token": token,
                     "account": account, "partition": partition, "has_gpu": "gpu" in gres.lower()})
    require(len({r["job_id"] for r in rows}) == len(rows), "Duplicate queue ID")
    return rows


def allocated_cost(row, *, now, settle_seconds=60, synthetic_cpu_only=False):
    """None means delayed/incomplete accounting: keep the whole reservation."""
    require(row["restarts"] == 0, "Requeue detected; allocation history requires manual audit")
    if row["state"] not in TERMINAL or row["end"] is None:
        return None
    if now - row["end"] < settle_seconds:
        return None
    elapsed = integer(row["elapsed_seconds"], "elapsed")
    gpus = row["allocated_gpus"]
    if row["start"] is None:
        if row["state"] == "CANCELLED" and elapsed == 0 and gpus in (None, 0):
            return 0
        return None
    if synthetic_cpu_only:
        require(row["requested_gpus"] in (None, 0) and gpus in (None, 0), "GPU in CPU-only transaction")
        require(bool(row["allocated_tres"]) and "cpu" in row["allocated_tres"], "Missing CPU allocation evidence")
        require(row["end"] >= row["start"], "Invalid accounting interval")
        return 0
    if gpus is None or gpus == 0:
        return None
    require(row["end"] >= row["start"], "Invalid accounting interval")
    # ElapsedRaw is authoritative allocation time, not Python wall time or utilisation.
    return elapsed * gpus


class SlurmAccounting:
    """Stage 4C supplies a verified profile; commands query only the current user."""
    def __init__(self, profile, runner=None):
        self.profile = profile
        self.runner = runner or self._run

    @staticmethod
    def _run(argv):
        env = dict(os.environ, TZ="UTC", SLURM_TIME_FORMAT="standard", LC_ALL="C")
        try:
            result = subprocess.run(argv, capture_output=True, text=True, check=True, timeout=30, env=env)
        except (OSError, subprocess.SubprocessError) as exc:
            raise ResourceError("Scheduler query unavailable") from exc
        require(not result.stderr.strip(), "Scheduler query warning requires review")
        return result.stdout

    def snapshot(self, *, since, user):
        require(re.fullmatch(r"[A-Za-z0-9_.-]+", user) is not None, "Invalid scheduler user")
        slurm_since = datetime.fromtimestamp(timestamp(since), timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
        cluster = self.profile["cluster"]
        fields = [f + ("%1000" if f in {"ReqTRES", "AllocTRES", "Comment"} else "%100") for f in FIELDS]
        executables = self.profile.get("scheduler_executables", {})
        accounting = self.runner([executables.get("sacct", "sacct"), "--allocations", "--duplicates", "--noheader", "--parsable2",
                                  "--clusters", cluster, "--user", user, "--starttime", slurm_since,
                                  "--format", ",".join(fields)])
        queue = self.runner([executables.get("squeue", "squeue"), "--noheader", "--local", "--user", user,
                             "--format=%i|%T|%k|%a|%P|%b"])
        return {"complete": True, "captured_at": utc_now(), "since": since, "cluster": cluster,
                "accounting": parse_sacct(accounting), "queue": parse_squeue(queue, cluster)}
