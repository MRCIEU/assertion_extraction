"""Paired document-level statistical analysis and evidence-bound research reports.

Whole-document resampling preserves within-document dependence. The intervals
describe evaluation-population sampling, not training-seed variability.
Native target definitions and valid common-space comparisons remain distinct."""
from __future__ import annotations

import argparse
import collections
import csv
import html
import json
import math
import random
from pathlib import Path

from schema_study.extraction_evaluation.joint_scoring import canonical, digest, prf, projection_maps

VERSION = "formal-granularity-analysis/2.0.0"
CAUTIONS = [
    "单一训练种子：测试文档 bootstrap 区间不代表训练随机性。",
    "跨 Qwen 与 BiomedBERT 的差异不能解释为架构的独立因果效应。",
    "不同 native 标签定义的 F1 不作同任务直接比较；配对效应使用相同 common space。",
    "层级标识符不是等间隔数值；比较基于显式层级边与合法共同投影。",
]


def _score(documents, sampled, metric):
    if metric == "entity_argument_accuracy":
        total = sum(documents[d]["typing_total"] for d in sampled)
        return sum(documents[d]["typing_correct"] for d in sampled) / total if total else None
    key = {"strict_assertion_f1": "strict", "predicate_f1": "predicates", "relation_detection_f1": "existence"}[metric]
    counts = {c: sum(documents[d][key].get(c, 0) for d in sampled) for c in ("tp", "fp", "fn")}
    return prf(**counts)["f1"]


def _quantile(values, q):
    ordered = sorted(values)
    p = (len(ordered) - 1) * q
    lo, hi = math.floor(p), math.ceil(p)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (p - lo)


def paired_contrast(records, weights, *, metric="strict_assertion_f1", replicates=2000, seed=13, population_policy="exact"):
    """Recompute micro metrics after paired whole-document resampling.

    Intersection mode only retains whole documents with identical candidate
    identities in every record. It never silently intersects individual assertions.
    """
    if len(records) != len(weights) or len(records) < 2 or not any(weights):
        raise ValueError("A contrast requires aligned nonzero coefficients")
    if replicates < 1 or not isinstance(replicates, int):
        raise ValueError("Positive bootstrap replicate count required")
    if population_policy not in ("exact", "common_complete_documents"):
        raise ValueError("Unknown population policy")
    spaces = {canonical(r["comparison_space"]) for r in records}
    datasets = {(r.get("dataset"), r.get("split")) for r in records}
    if len(spaces) != 1 or len(datasets) != 1:
        raise ValueError("Paired contrast requires identical task space and evaluation dataset")
    if metric == "entity_argument_accuracy" and any(r["metrics"]["entity_argument_accuracy"] is None for r in records):
        raise ValueError("Typing at an uninformative root is not an estimand")
    docs = [r["per_document"] for r in records]
    common = set.intersection(*(set(d) for d in docs))
    matched = sorted(d for d in common if len({canonical(sorted(x[d]["units"])) for x in docs}) == 1)
    if population_policy == "exact" and any(set(matched) != set(d) for d in docs):
        raise ValueError("Different candidate populations; choose an explicit whole-document intersection estimand")
    if not matched:
        raise ValueError("No matched complete evaluation documents")
    def contrast(sample):
        return sum(weight * _score(record, sample, metric) for weight, record in zip(weights, docs))
    rng = random.Random(seed)
    draws = [contrast(rng.choices(matched, k=len(matched))) for _ in range(replicates)]
    return {"metric": metric, "weights": list(weights), "estimate": contrast(matched),
            "ci95_percentile": [_quantile(draws, .025), _quantile(draws, .975)],
            "replicates": replicates, "bootstrap_seed": seed, "resampling_unit": "document",
            "matched_documents": len(matched), "population_policy": population_policy,
            "excluded_documents_per_condition": [len(d) - len(matched) for d in docs],
            "matched_candidates": sum(docs[0][d]["expected"] for d in matched),
            "comparison_space": records[0]["comparison_space"],
            "conditions": [r.get("condition_id") for r in records],
            "training_seed_uncertainty_estimated": False, "multiplicity_adjusted": False,
            "interpretation": "Descriptive paired uncertainty conditional on fitted single-seed models; not confirmatory multiplicity-controlled testing."}


def paired_difference(first, second, **kwargs):
    """Return second minus first under a common evaluation population."""
    return paired_contrast([first, second], [-1, 1], **kwargs)


def granularity_interaction(e0p0, e1p0, e0p1, e1p1, **kwargs):
    return paired_contrast([e0p0, e1p0, e0p1, e1p1], [1, -1, -1, 1], **kwargs)


def hierarchy_edges(schema, key):
    """Adjacent accepted global cuts, explicitly verified as deterministic coarsenings."""
    levels = schema[key]
    result = []
    root_e = schema["levels"][0]["level_id"]
    root_p = schema["predicate_levels"][0]["level_id"]
    for coarse, fine in zip(levels, levels[1:]):
        if key == "levels":
            projection_maps(schema, fine["level_id"], coarse["level_id"], root_p, root_p)
        else:
            projection_maps(schema, root_e, root_e, fine["level_id"], coarse["level_id"])
        result.append((coarse["level_id"], fine["level_id"]))
    return result


def semantic_specificity(schema):
    """Structural distinctions, not an estimate of biological truth or informativeness."""
    result = []
    universe = set(x for cat in schema["predicate_levels"][-1]["categories"] for x in cat["fine_members"])
    for level in schema["predicate_levels"]:
        for cat in level["categories"]:
            result.append({"axis": "predicate", "level": level["level_id"], "label": cat["label"],
                           "native_labels_retained": len(cat["fine_members"]),
                           "structural_specificity_bits": math.log2(len(universe) / len(cat["fine_members"])),
                           "interpretation": "Uniform-native-label partition descriptor; not empirical information or biological specificity."})
    for level in schema["levels"]:
        for cat in level["categories"]:
            support = cat.get("training_support", {})
            result.append({"axis": "entity", "level": level["level_id"], "label": cat["label"],
                           "parent_id": cat.get("parent_id"), "residual": cat.get("residual", False),
                           "training_support": support,
                           "interpretation": "Explicit category membership and residual status; no numeric level-distance assumption."})
    return result


def analyse_common_effects(records, schema, *, replicates=2000, seed=13):
    """Calculate available controlled comparisons; record missing/incompatible cells."""
    common = [r for r in records if r.get("evaluation_mode") == "common"]
    strata = collections.defaultdict(dict)
    for r in common:
        space = canonical(r["comparison_space"])
        key = (r["dataset"], r["split"], space)
        cell = (r["group"], r["source_level"]["entity"], r["source_level"]["predicate"])
        if cell in strata[key]:
            raise ValueError("Duplicate analysis cell")
        strata[key][cell] = r
    effects = []
    eedges, pedges = hierarchy_edges(schema, "levels"), hierarchy_edges(schema, "predicate_levels")
    es = [r["level_id"] for r in schema["levels"]]
    ps = [r["level_id"] for r in schema["predicate_levels"]]
    def emit(kind, coords, rows, weights, stratum):
        value = {"effect": kind, "coordinates": coords, "dataset": stratum[0], "split": stratum[1], "comparison_space": json.loads(stratum[2])}
        if any(row is None for row in rows):
            value.update(status="MISSING_RESULTS", statistics=None)
        else:
            try:
                value.update(status="CALCULATED", statistics=paired_contrast(rows, weights, replicates=replicates, seed=seed))
            except ValueError as error:
                value.update(status="INCOMPATIBLE_POPULATION", statistics=None, reason=str(error))
        effects.append(value)
    for key, cells in sorted(strata.items()):
        for group in ("A", "B", "C"):
            for e0, e1 in eedges:
                for p in ps:
                    emit("entity_edge", [group, e0, e1, p], [cells.get((group, e, p)) for e in (e0, e1)], [-1, 1], key)
            for p0, p1 in pedges:
                for e in es:
                    emit("predicate_edge", [group, e, p0, p1], [cells.get((group, e, p)) for p in (p0, p1)], [-1, 1], key)
            for e0, e1 in eedges:
                for p0, p1 in pedges:
                    emit("entity_predicate_interaction", [group, e0, e1, p0, p1], [cells.get((group, e, p)) for e, p in ((e0,p0),(e1,p0),(e0,p1),(e1,p1))], [1,-1,-1,1], key)
        for e in es:
            for p in ps:
                for first, second in (("A", "B"), ("B", "C")):
                    emit("model_comparison", [first, second, e, p], [cells.get((g,e,p)) for g in (first,second)], [-1,1], key)
    return effects


def _flat(record):
    m = record["metrics"]
    return {"condition_id": record["condition_id"], "group": record["group"], "dataset": record["dataset"], "split": record["split"],
            "entity_level": record["source_level"]["entity"], "predicate_level": record["source_level"]["predicate"],
            "evaluation_mode": record["evaluation_mode"], "comparison_space": canonical(record["comparison_space"]),
            "expected": record["coverage"]["expected"], "valid": record["coverage"]["valid"],
            "strict_f1": m["strict_assertion"]["f1"], "predicate_micro_f1": m["predicate_classification"]["micro"]["f1"],
            "predicate_macro_supported_f1": m["predicate_classification"]["macro_gold_supported"]["f1"],
            "entity_accuracy": m["entity_argument_accuracy"], "joint_exact_accuracy": m["joint_exact_accuracy"],
            "population_sha256": record["population_sha256"]}


def _write_table(path, rows):
    path.with_suffix(".json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.with_suffix(".csv").open("w", newline="") as handle:
        if not columns:
            handle.write("status\nNO_RESULTS\n")
            return
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: canonical(v) if isinstance(v,(dict,list)) else v for k,v in row.items()})


def _bars(path, rows, title, field="strict_f1"):
    """Standalone SVG. Empty evidence has no axes or invented values."""
    usable = [row for row in rows if isinstance(row.get(field), (int,float))]
    height = max(100, 55 + 22 * len(usable))
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="980" height="{height}" viewBox="0 0 980 {height}">', '<rect width="100%" height="100%" fill="white"/>', f'<text x="12" y="22" font-family="sans-serif" font-size="15">{html.escape(title)}</text>']
    if not usable:
        parts.append('<text x="12" y="58" font-family="sans-serif" font-size="13">No accepted scientific results available.</text>')
    maximum = max([abs(row[field]) for row in usable] + [1])
    signed = any(row[field] < 0 for row in usable)
    for i, row in enumerate(usable):
        y = 43 + i * 22
        label = str(row.get("condition_id", row.get("label", i))) + " " + str(row.get("dataset", ""))
        value = row[field]
        width = (200 if signed else 440) * abs(value) / maximum
        baseline = 650 if signed else 440
        x = baseline - width if value < 0 else baseline
        parts += [f'<text x="12" y="{y+11}" font-family="sans-serif" font-size="11">{html.escape(label)}</text>', f'<line x1="{baseline}" y1="{y-2}" x2="{baseline}" y2="{y+15}" stroke="#999"/>', f'<rect x="{x:.3f}" y="{y}" width="{width:.3f}" height="13" fill="#285f8f"/>', f'<text x="895" y="{y+11}" font-family="sans-serif" font-size="11">{value:.4f}</text>']
    parts.append('</svg>')
    path.write_text("\n".join(parts))


def generate_report(matrix, evaluations, schema, output, *, dataset_statistics=None, resource_records=None,
                    evaluation_splits=(("biored","test"),("bc8","bc8")), synthetic=False,
                    bootstrap_replicates=2000, seed=13, planning_plan=None,
                    reporting_receipts=(), checkpoint_receipts=(), elapsed_hours=None):
    """Build evidence-only tables; WP-F1P allows predefined interim comparisons.

    Actual score records must carry accepted=True, synthetic=False, and a linked
    formal-result provenance receipt. Its validity is owned by execution acceptance.
    Unaccepted
    records remain in the completeness audit but never enter scientific tables.
    This function does not treat a measured profiling result as a formal result.
    """
    output = Path(output)
    if synthetic and "synthetic" not in str(output).lower():
        raise ValueError("Synthetic reports require an explicitly synthetic output path")
    output.mkdir(parents=True, exist_ok=False)
    matrix = list(matrix)
    if {row["group"] for row in matrix} != {"A","B","C"}:
        raise ValueError("Formal reporting requires exactly groups A/B/C")
    ids = [row["condition_id"] for row in matrix]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate formal condition")
    valid_condition = {row["condition_id"]: row for row in matrix}
    records = list(evaluations)
    accepted, rejected = [], []
    for row in records:
        if row.get("condition_id") not in valid_condition or row.get("group") != valid_condition[row["condition_id"]]["group"]:
            raise ValueError("Result outside formal matrix")
        if bool(row.get("synthetic", False)) != synthetic:
            raise ValueError("Cannot mix synthetic and actual scientific records")
        condition = valid_condition[row["condition_id"]]
        if any(condition.get(key) is not None and condition[key] != row["source_level"][axis]
               for key, axis in (("entity_level", "entity"), ("predicate_level", "predicate"))):
            raise ValueError("Result source granularity differs from formal condition")
        if row.get("schema_sha256") != digest(schema):
            raise ValueError("Result schema differs from report schema")
        provenance = row.get("formal_result_provenance", {})
        bound = provenance.get("purpose") == "formal_execution" and all(
            isinstance(provenance.get(key), str) and len(provenance[key]) == 64
            and all(c in "0123456789abcdef" for c in provenance[key])
            for key in ("protocol_sha256", "dataset_sha256", "execution_receipt_sha256"))
        bound = bound and (not condition.get("protocol_sha256") or condition["protocol_sha256"] == provenance.get("protocol_sha256"))
        prescribed = (row["dataset"], row["split"]) in evaluation_splits
        if row.get("accepted") is True and prescribed and (synthetic or bound):
            accepted.append(row)
        else:
            rejected.append(row)
    keys = [(r["condition_id"],r["dataset"],r["split"],r["evaluation_mode"],canonical(r["comparison_space"])) for r in accepted]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate accepted scientific result")
    native = {(r["condition_id"],r["dataset"],r["split"]):r for r in accepted if r["evaluation_mode"]=="native"}
    completeness = []
    for row in matrix:
        for dataset, split in evaluation_splits:
            found = native.get((row["condition_id"],dataset,split))
            completeness.append({"condition_id":row["condition_id"],"group":row["group"],"dataset":dataset,"split":split,
                                 "status":"VALIDATED" if found and found["coverage"].get("execution_complete", False) else "INCOMPLETE_EXECUTION" if found else "MISSING_RESULTS",
                                 "valid_fraction":found["coverage"]["valid_fraction"] if found else None,
                                 "model_invalid_fraction":found["coverage"].get("model_invalid_fraction") if found else None,
                                 "complete_and_valid":found["coverage"]["complete_and_valid"] if found else None,
                                 "execution_complete":found["coverage"].get("execution_complete", False) if found else None})
    complete = bool(completeness) and all(r["status"]=="VALIDATED" for r in completeness)
    rows = [_flat(r) for r in accepted]
    effects = analyse_common_effects(accepted, schema, replicates=bootstrap_replicates, seed=seed)
    common_rows = [r for r in rows if r["evaluation_mode"]=="common"]
    generalisation = []
    by_condition = collections.defaultdict(list)
    for row in rows:
        by_condition[(row["condition_id"],row["evaluation_mode"],row["comparison_space"])].append(row)
    for (condition, mode, space), values in sorted(by_condition.items()):
        br = next((v for v in values if v["dataset"]=="biored" and v["split"]=="test"),None)
        bc = next((v for v in values if v["dataset"]=="bc8"),None)
        generalisation.append({"condition_id":condition,"evaluation_mode":mode,"comparison_space":space,
                               "biored_test_f1":br["strict_f1"] if br else None,"bc8_f1":bc["strict_f1"] if bc else None,
                               "external_minus_internal_f1":bc["strict_f1"]-br["strict_f1"] if br and bc else None,
                               "paired_documents":False,"interpretation":"Different corpora; descriptive generalisation gap, not a paired-document contrast."})
    per_class = []
    errors = []
    for r in accepted:
        for component in ("entity_argument","predicate_classification"):
            if r["metrics"][component] is not None:
                for label, v in r["metrics"][component]["per_class"].items():
                    per_class.append({"condition_id":r["condition_id"],"dataset":r["dataset"],"split":r["split"],"mode":r["evaluation_mode"],"component":component,"label":label,**v})
        errors.append({"condition_id":r["condition_id"],"dataset":r["dataset"],"split":r["split"],"mode":r["evaluation_mode"],**r["error_decomposition"],"coverage":r["coverage"]})
    resources = list(resource_records or [])
    if any(not row.get("accounting_unit") or row.get("source") is None for row in resources):
        raise ValueError("Resource records require actual accounting units and provenance")
    sections = {
        "01_dataset_granularity":list(dataset_statistics or []),
        "02_qwen_zero_shot":[r for r in rows if r["group"]=="A" and r["evaluation_mode"]=="native"],
        "03_qwen_qlora":[r for r in rows if r["group"]=="B" and r["evaluation_mode"]=="native"],
        "04_biomedbert":[r for r in rows if r["group"]=="C" and r["evaluation_mode"]=="native"],
        "05_common_level_comparisons":common_rows,
        "06_cross_dataset":generalisation,
        "07_granularity_interactions":effects,
        "08_error_decomposition":errors,
        "09_resource_consumption":resources,
        "10_completeness_validity":completeness,
    }
    for name, values in sections.items():
        _write_table(output/name, values)
        field = "external_minus_internal_f1" if name.startswith("06") else "valid_fraction" if name.startswith("10") else "strict_f1"
        figure_values = values
        if name.startswith("01"):
            figure_values = [{"label":str(row.get("condition_id",row.get("split",index))),"value":row.get("examples",row.get("candidate_count",row.get("candidates")))} for index,row in enumerate(values)]
            field = "value"
        elif name.startswith("07"):
            figure_values = [{"label":canonical(row["coordinates"]),"value":row["statistics"]["estimate"]} for row in values if row.get("statistics")]
            field = "value"
        elif name.startswith("08"):
            figure_values = [{"condition_id":row["condition_id"],"dataset":row["dataset"],"value":row.get("invalid_or_missing",0)} for row in values]
            field = "value"
        elif name.startswith("09"):
            figure_values = [{"label":str(row.get("condition_id",index))+" ["+row["accounting_unit"]+"]","value":row.get("consumed",row.get("actual_usage"))} for index,row in enumerate(values)]
            field = "value"
        _bars(output/(name+".svg"), figure_values, ("SYNTHETIC TEST — " if synthetic else "") + name, field)
    _write_table(output/"per_class", per_class)
    _write_table(output/"semantic_specificity", semantic_specificity(schema))
    summary = {"version":VERSION,"synthetic":synthetic,"interim_scientific_report_complete":complete and not synthetic,
               "expected_evaluation_cells":len(completeness),"validated_evaluation_cells":sum(r["status"]=="VALIDATED" for r in completeness),
               "unaccepted_result_records":len(rejected),"sections":list(sections),"matrix_sha256":digest(matrix),"schema_sha256":digest(schema),
               "status":"SYNTHETIC_TEST_ONLY" if synthetic else "COMPLETE" if complete else "AWAITING_FORMAL_RESULTS",
               "formal_result_admission":"accepted flag plus linked protocol/dataset/execution receipt digests; execution acceptance owns signature/content verification",
               "limitations":CAUTIONS,"no_invented_performance_values":True}
    # The full production frame must use checkpoint/dev-aware progress receipts.
    # Keep historical small synthetic analysis fixtures backward compatible.
    if planning_plan is not None or len(matrix)==72:
        from schema_study.execution.experiment_waves import reporting_snapshot, wave
        from schema_study.extraction.joint_extraction import configurations
        frame=planning_plan
        if frame is None:
            cfg=configurations()
            frame={'matrix_sha256':digest(matrix),'conditions':[
                {'condition':c,'wave':wave(c['granularity']),'checkpoint_required':c['group']!='A',
                 'checkpoint_selection':cfg[c['group']]['scientific'].get('checkpoint_selection'),
                 'configuration_sha256':digest(cfg[c['group']]),
                 'required_splits':(['biored/dev'] if c['group']!='A' else [])+['biored/test','bc8/bc8']} for c in matrix]}
        if frame['matrix_sha256']!=digest(matrix):raise ValueError('Reporting plan matrix differs')
        # A completion summary cannot promote an absent score artifact into results.
        # Dev/checkpoint inventories are separately admitted by execution acceptance.
        for receipt in reporting_receipts:
            if receipt.get('accepted') is True and receipt.get('complete_population') is True and receipt['split'] in ('biored/test','bc8/bc8'):
                dataset,split=receipt['split'].split('/')
                record=native.get((receipt['condition_id'],dataset,split))
                if record is None or not record['coverage'].get('execution_complete') or receipt.get('result_sha256')!=digest(record):
                    raise ValueError('Interim receipt lacks matching complete native evaluation artifact')
        progress=reporting_snapshot(frame,reporting_receipts,checkpoint_receipts,elapsed_hours=elapsed_hours)
        (output/'incremental_progress.json').write_text(json.dumps(progress,ensure_ascii=False,indent=2)+'\n')
        summary.update(reporting_state=progress['state'],full_conventional_matrix_complete=progress['full_conventional_matrix_complete'],
                       final_project_report_complete=False,
                       interim_scientific_report_complete=not synthetic and progress['state']!='technical_progress',
                       status='SYNTHETIC_TEST_ONLY' if synthetic else progress['state'].upper(),
                       final_report_requires='Full prescribed evaluations, accepted selected checkpoints, development reporting and semantic deliverables')
    (output/"analysis_manifest.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")
    prose = ["# 正式粒度实验阶段报告", "", "状态："+summary["status"], "", "本报告仅汇总已验收的正式结果；缺失结果为空，不填零，也不使用 profiling 或历史不兼容实验替代。", ""]
    for name in sections:
        prose += ["## "+name,"",f"见 `{name}.json`、`{name}.csv` 与 `{name}.svg`。",""]
    prose += ["## 解释边界",""]+["- "+line for line in CAUTIONS]
    (output/"interim_report.zh.md").write_text("\n".join(prose)+"\n")
    return summary


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix",type=Path,required=True)
    parser.add_argument("--evaluations",type=Path,required=True,help="JSON list of evaluation result paths")
    parser.add_argument("--schema",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--dataset-statistics",type=Path)
    parser.add_argument("--resources",type=Path)
    parser.add_argument("--synthetic",action="store_true")
    parser.add_argument("--bootstrap-replicates",type=int,default=2000)
    parser.add_argument('--planning-plan',type=Path)
    parser.add_argument('--reporting-receipts',type=Path)
    parser.add_argument('--checkpoint-receipts',type=Path)
    parser.add_argument('--elapsed-hours',type=float)
    args=parser.parse_args(argv)
    matrix=[json.loads(line) for line in args.matrix.read_text().splitlines() if line.strip()]
    records=[json.loads(Path(path).read_text()) for path in json.loads(args.evaluations.read_text())]
    generate_report(matrix,records,json.loads(args.schema.read_text()),args.output,
                    dataset_statistics=json.loads(args.dataset_statistics.read_text()) if args.dataset_statistics else None,
                    resource_records=json.loads(args.resources.read_text()) if args.resources else None,
                    synthetic=args.synthetic,bootstrap_replicates=args.bootstrap_replicates,
                    planning_plan=json.loads(args.planning_plan.read_text()) if args.planning_plan else None,
                    reporting_receipts=json.loads(args.reporting_receipts.read_text()) if args.reporting_receipts else (),
                    checkpoint_receipts=json.loads(args.checkpoint_receipts.read_text()) if args.checkpoint_receipts else (),elapsed_hours=args.elapsed_hours)


if __name__=="__main__":
    main()
