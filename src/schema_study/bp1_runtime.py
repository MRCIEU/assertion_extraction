"""Fail-closed execution entry point; missing cross-stage integration is a blocker."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from schema_study.bp1_execution import ExecutionBlocked, allocation_check, digest, file_checks, manifest_check, require, slurm_fields, time_seconds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode")
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    plan = json.loads(args.manifest.read_text())
    manifest_check(plan,execute=True)  # Disabled proposals stop before integration/imports.
    require(args.mode == plan["mode"], "Script and manifest modes differ")
    repository = Path(__file__).resolve().parents[2]
    refs = file_checks(plan,repository)
    require(Path(sys.executable).absolute() == Path(plan["python"]).absolute(), "Wrong Python environment")
    job_id = os.environ.get("SLURM_JOB_ID", "")
    require(job_id.isdigit(), "Slurm allocation required")
    scheduler = refs["environment"]["scheduler_executables"]
    require(Path(scheduler["scontrol"]).is_absolute(), "Explicit scheduler executable required")
    job = slurm_fields(subprocess.check_output([scheduler["scontrol"],"show","job",job_id,"-o"],text=True))
    try:
        from schema_study.stage4_integrated_execution import integrate
    except ImportError as exc:
        raise ExecutionBlocked("Stage 4A/B/D integration is absent; no model loading allowed") from exc
    allocation_deadline = time.monotonic() + max(0, time_seconds(job["TimeLimit"]) - time_seconds(job["RunTime"]))
    bindings = integrate(plan,refs)
    # The only budget interface: atomically claim an EXISTING Stage 4D reservation.
    # The context must retain failed/interrupted allocations for later sacct settlement.
    # It must not release estimated remaining hours on a Python exception.
    with bindings.claim_existing_reservation(digest(args.manifest),job_id):
        bindings.validate_assets()  # Stage 4B: metadata/hash/environment, never weights.
        for key in ("HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE","HF_HUB_DISABLE_IMPLICIT_TOKEN"):
            require(os.environ.get(key) == "1", "Offline environment required")
        devices = []
        if plan["resources"]["gpus"]:
            import torch
            for index in range(torch.cuda.device_count()):
                prop = torch.cuda.get_device_properties(index)
                devices.append({"name":prop.name,"memory_mib":prop.total_memory//(1024**2),"bf16_supported":prop.major>=8 and torch.cuda.is_bf16_supported()})
        bindings.validate_allocation(job,dict(os.environ),devices)
        rows = bindings.prepare_task()  # Stage 4A: frozen population and exact tokenisation.
        output = Path(plan["output_dir"])
        output.mkdir(parents=True,exist_ok=False)
        (output/"allocation.PRIVATE.json").write_text(json.dumps({"job":job,"visible_devices":devices},indent=2))
        def stop(signum,frame):
            raise InterruptedError("Allocation stopping; no retry or resubmission")
        signal.signal(signal.SIGTERM,stop)
        signal.signal(signal.SIGUSR1,stop)
        if plan["mode"] == "cpu_prepare":
            bindings.cpu_prepare(output)
        elif 'production_wave' in bindings.task:
            from schema_study.production_execution import execute_wave
            execute_wave(bindings, rows, output, allocation_deadline=allocation_deadline)
        else:
            from schema_study.bp1_smoke import execute_backend
            execute_backend(plan,rows,bindings,output)


if __name__ == "__main__":
    try:
        main()
    except (ExecutionBlocked,KeyError,ValueError,FileNotFoundError):
        # Private values are never interpolated into a potentially public job log.
        print("BLOCKED: execution prerequisites missing or incompatible; inspect private manifests.",file=sys.stderr)
        raise SystemExit(2)
