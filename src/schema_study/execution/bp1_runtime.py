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

from schema_study.execution.bp1_execution import ExecutionBlocked, allocation_check, digest, file_checks, manifest_check, require, slurm_fields, time_seconds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode")
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    plan = json.loads(args.manifest.read_text())
    manifest_check(plan,execute=True)  # Disabled proposals stop before integration/imports.
    require(args.mode == plan["mode"], "Script and manifest modes differ")
    repository = Path(__file__).resolve().parents[3]
    refs = file_checks(plan,repository)
    require(Path(sys.executable).absolute() == Path(plan["python"]).absolute(), "Wrong Python environment")
    job_id = os.environ.get("SLURM_JOB_ID", "")
    require(job_id.isdigit(), "Slurm allocation required")
    scheduler = refs["environment"]["scheduler_executables"]
    require(Path(scheduler["scontrol"]).is_absolute(), "Explicit scheduler executable required")
    job = slurm_fields(subprocess.check_output([scheduler["scontrol"],"show","job",job_id,"-o"],text=True))
    try:
        from schema_study.execution.runtime_binding import integrate
    except ImportError as exc:
        raise ExecutionBlocked("Stage 4A/B/D integration is absent; no model loading allowed") from exc
    allocation_deadline = time.monotonic() + max(0, time_seconds(job["TimeLimit"]) - time_seconds(job["RunTime"]))
    bindings = integrate(plan,refs)
    if refs.get('task',{}).get('version') in ('semantic-task-v1','semantic-task-v2'):
        from schema_study.execution.allocation_time import AllocationTime
        bindings.allocation_time=AllocationTime(max(1,allocation_deadline-time.monotonic()),90)
    from schema_study.execution.smoke_observation import SmokeObservation, gpu_process_memory
    output = Path(plan["output_dir"])
    output.mkdir(parents=True,exist_ok=False)
    observation = SmokeObservation(output)
    bindings.observation = observation
    def stop(signum,frame):
        if hasattr(bindings,"allocation_time"):bindings.allocation_time.request_stop();return
        raise InterruptedError("Allocation stopping; no retry or resubmission")
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGUSR1,stop)
    try:
        observation.stage("runtime_claim")
        # Claim never releases budget on exception; terminal sacct owns settlement.
        with bindings.claim_existing_reservation(digest(args.manifest),job_id):
            observation.stage("device_and_allocation_validation")
            bindings.validate_environment()
            if plan["resources"]["gpus"]:
                from schema_study.execution.cuda_probe import device_gate
                device_gate(bindings,job,dict(os.environ),output)
            else:
                bindings.validate_allocation(job,dict(os.environ),[])
            observation.stage("asset_verification")
            bindings.validate_assets()
            observation.stage("assets_verified", checkpoint_verification_seconds=getattr(bindings,"checkpoint_verification_seconds",None))
            observation.stage("exact_task_validation")
            rows = bindings.prepare_task()
            if plan["mode"] == "cpu_prepare":
                bindings.cpu_prepare(output)
            elif "production_wave" in bindings.task:
                from schema_study.execution.production_execution import execute_wave
                observation.stage("production_backend_start")
                execute_wave(bindings, rows, output, allocation_deadline=allocation_deadline)
            else:
                from schema_study.execution.bp1_smoke import execute_backend
                try:
                    execute_backend(plan,rows,bindings,output)
                finally:
                    if hasattr(bindings, "seal_results"):
                        bindings.seal_results(output, rows)
            observation.complete()
    except BaseException as exc:
        torch_module=sys.modules.get('torch')
        if torch_module is not None and torch_module.cuda.is_initialized():
            try:
                observation.state['failure_memory']={"peak_allocated_bytes":torch_module.cuda.max_memory_allocated(),"peak_reserved_bytes":torch_module.cuda.max_memory_reserved(),**gpu_process_memory()}
            except Exception:
                observation.state['failure_memory_unavailable']=True
        observation.failure(exc)
        raise


if __name__ == "__main__":
    try:
        main()
    except (ExecutionBlocked,KeyError,ValueError,FileNotFoundError):
        # Private values are never interpolated into a potentially public job log.
        print("BLOCKED: execution prerequisites missing or incompatible; inspect private manifests.",file=sys.stderr)
        raise SystemExit(2)
