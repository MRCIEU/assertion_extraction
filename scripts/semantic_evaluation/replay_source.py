"""Offline forensic replay of the fixed source receipts. Never launches a model."""
from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path

from schema_study.execution.experiment_governance import file_hash, read_bound
from schema_study.semantics.semantic_runtime import verify_results, parse_semantic
from schema_study.semantics.semantic_evaluation import stable_hash
from schema_study.source_grounded.pilot import check
from schema_study.source_grounded.receipts import inspect_allocation


def counts(report):
    totals = Counter()
    totals["joint_sentences"] = sum(len(roles) == 2 for roles in
                                    report.get("annotated_roles_by_sentence", {}).values())
    for finding in report["findings"]:
        if "annotated_roles" in finding:
            totals["finding_roles_" + str(len(finding["annotated_roles"]))] += 1
            totals["masked_findings"] += finding["masked_finding"] is not None
        totals["findings"] += 1
        for a in finding["atoms"]:
            totals["atoms"] += 1
            totals.update(a["issues"])
            totals["anchored"] += a.get("quote") is not None
            totals["whole_sentence"] += bool(a.get("quote") and a["quote"]["whole_sentence"])
            totals["scope_valid"] += bool(a.get("in_scope"))
            totals["review_only"] += int(a["strict_isolated"])
            totals["source_only"] += a.get("source_only_mask") is not None
            totals["source_roles_" + str(len(a.get("source_roles", [])))] += 1
            for z in a["references"]:
                totals["references"] += 1
                totals["numeric"] += bool(z.get("numeric"))
                totals["identifier_exact"] += bool(z.get("identity"))
                totals["single_match"] += z.get("count") == 1
                totals["missing"] += z.get("count") == 0
                totals["single_and_valid_name"] += z.get("count") == 1 and bool(z.get("identity"))
                totals["different_annotated_surface"] += bool(z.get("alternative_in_quote"))
                totals["verified_occurrence"] += z["normalised"] is not None
                totals["verified_in_scope"] += bool(a.get("in_scope")) and z["normalised"] is not None
                totals["count_conflicts"] += "count_disagreement" in z["issues"]
    return totals


def replay(handoff, controls):
    resume = json.loads(handoff.read_text())
    source = resume["source"]
    manifest = read_bound(source["manifest"])
    check(manifest["execution_id"] == source["execution_id"]
          and manifest["output_dir"] == source["output_dir"], "Wrong execution")
    folder = Path(manifest["output_dir"])
    task = read_bound(manifest["manifests"]["task"])
    requests = read_bound(task["rows"])
    check(len(requests) == 4 and requests == [r["source"]["request"] for r in controls],
          "Controls changed")
    cert = {(r["source"]["request"]["source_hash"], e["sentence"]["sentence_id"]):
            dict(quotation=e["sentence"]["quotation"], score=e["certainty"]["result"]["value"],
                 truncated=e["certainty"]["result"]["truncated"])
            for r in controls for e in r["source"]["sentences"]}
    receipt = verify_results(folder, manifest["resource_identity"])
    raw = folder/"predictions.PRIVATE.jsonl"
    times = folder/"request_timing.PRIVATE.jsonl"
    rows = list(map(json.loads, raw.read_text().splitlines()))
    timings = list(map(json.loads, times.read_text().splitlines()))
    check(receipt["complete"] and not receipt["trailing_partial_line"]
          and receipt["results"] == rows and len(rows) == len(timings) == len(requests)
          and receipt["resource_record_id"] == source["execution_id"], "Incomplete or foreign evidence")
    audited = inspect_allocation(folder, requests, manifest["resource_identity"], timings, cert)
    out = []
    total = Counter()
    for q, row, audit in zip(requests, rows, audited):
        check(row["execution"] == manifest["resource_identity"] and row["cache_key"] == q["cache_key"]
              and row["resource_record_id"] == source["execution_id"]
              and row["completion_tokens"] == len(row["generated_ids"])
              and row["prompt_tokens"] == q["input_tokens"], "Record identity changed")
        original = parse_semantic(dict(semantic_request=q, method=task["method"]),
                                  row["raw"], row["finish_reason"] == "eos")
        check(original["status"] == row["status"] and original["prediction"] == row["prediction"],
              "Strict outcome changed")
        report = audit["correspondence_audit"]
        check(report["raw_sha256"] == stable_hash(row["raw"]) and not report["final_eligible"],
              "Audit provenance changed")
        summary = counts(report)
        total.update(summary)
        out.append(dict(original_status=row["status"], audit=report, counts=summary,
                        strict_complete=audit["structurally_complete"]))
    check(len(out) == 4 and total["atoms"] == 21 and total["references"] == 38,
          "Unexpected fixed source control inventory")
    return dict(handoff_sha256=file_hash(handoff), controls_hash=stable_hash(controls),
                original_commit=resume["commit"], source_job=source["job"],
                receipt_sha256=file_hash(folder/"semantic_results.PRIVATE.json"),
                raw_sha256=file_hash(raw), timings_sha256=file_hash(times), cases=out, totals=total,
                final_eligible=False, reviewed=False, reference_denominator=None)


if __name__ == "__main__":
    parser = ArgumentParser()
    for arg in ("handoff", "controls", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    result = replay(args.handoff, json.loads(args.controls.read_text()))
    with args.output.open("x") as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    args.output.chmod(0o400)
    print(dict(result["totals"]))
