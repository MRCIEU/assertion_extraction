"""Offline resource planning CLI. Deliberately no approval/submission command."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from schema_study.execution.resource_contract import require
from schema_study.execution.resource_workload import combine_manifests, estimate_wave, plan_waves, summarize_workload


def build_report(bundle):
    workload = combine_manifests(bundle["task"], bundle["tokens"])
    estimates = []
    for scenario in bundle["scenarios"]:
        # Per-unit is a conservative loading scenario; packed waves are separate.
        rows = [estimate_wave([unit], scenario) for unit in workload["units"]]
        estimates.append({"scenario": scenario, "loading_policy": "one_load_per_atomic_unit",
                          "estimated_gpu_hours": sum(r["estimated_gpu_hours"] for r in rows),
                          "planning_gpu_hours": sum(r["planning_gpu_hours"] for r in rows),
                          "model_loads": len(rows), "is_execution_approval": False})
    single = next((s for s in bundle["scenarios"] if s["gpus"] == 1), None)
    require(single is not None, "A single-GPU planning scenario is required")
    plan = plan_waves(workload, bundle["approval"], single, bundle.get("accepted_receipts"))
    return {"status": "RESOURCE PLANNING IMPLEMENTATION READY", "final_execution_budget_approved": False,
            "synthetic": bundle.get("synthetic") is True, "workload": summarize_workload(workload),
            "scenario_estimates": estimates, "bounded_plan": plan,
            "missing_for_actual_approval": bundle.get("missing_for_actual_approval", [])}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="Private A/B/approval/scenario JSON bundle, or the synthetic example")
    parser.add_argument("output", type=Path, help="New external JSON report; never overwrite")
    args = parser.parse_args(argv)
    require(args.output.is_absolute(), "Use an explicit external output path")
    repository = Path(__file__).resolve().parents[3]
    require(repository not in args.output.resolve().parents, "Keep planning results outside Git checkout")
    bundle = json.loads(args.bundle.read_text())
    report = build_report(bundle)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print("Resource planning report written; execution remains disabled.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
