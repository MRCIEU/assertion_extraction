"""Conditional extraction evaluation on a common candidate population (CPU only).

Gold identities are private evaluation data and must never enter model inputs.
Missing and invalid predictions are abstentions, never observed negative outputs.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
from pathlib import Path

from schema_study.design.joint_contract import parse_output, validate_target

VERSION = "formal-joint-evaluation/2.0.0"
VALID = frozenset(("valid_positive", "valid_negative"))
GROUPS = frozenset(("A", "B", "C"))


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def example_id(row):
    if not isinstance(row, dict):
        raise ValueError("Prediction or reference record must be an object")
    value = row.get("example_id", row.get("request_id"))
    if not isinstance(value, str) or not value:
        raise ValueError("Missing canonical example identity")
    return value


def _levels(schema, key):
    levels = schema[key]
    result = {row["level_id"]: row for row in levels}
    if len(result) != len(levels):
        raise ValueError("Duplicate schema level")
    return result


def vocabularies(schema, entity_level, predicate_level):
    el = _levels(schema, "levels")[entity_level]["categories"]
    pl = _levels(schema, "predicate_levels")[predicate_level]["categories"]
    result = ([row["label"] for row in el], [row["label"] for row in pl])
    if any(not labels or len(labels) != len(set(labels)) for labels in result):
        raise ValueError("Invalid schema vocabulary")
    return result


def projection_maps(schema, source_entity, target_entity, source_predicate, target_predicate):
    """Use explicit entity parent edges and predicate memberships, never numeric levels."""
    levels = schema["levels"]
    positions = {row["level_id"]: i for i, row in enumerate(levels)}
    start, stop = positions[source_entity], positions[target_entity]
    if stop > start:
        raise ValueError("Unsupported finer entity projection")
    emap = {cat["label"]: cat["category_id"] for cat in levels[start]["categories"]}
    for i in range(start, stop, -1):
        cats = {cat["category_id"]: cat for cat in levels[i]["categories"]}
        parents = {cat["category_id"] for cat in levels[i - 1]["categories"]}
        if any(cats[cid].get("parent_id") not in parents for cid in emap.values()):
            raise ValueError("Unresolved entity projection")
        emap = {label: cats[cid]["parent_id"] for label, cid in emap.items()}
    target = {cat["category_id"]: cat["label"] for cat in levels[stop]["categories"]}
    emap = {label: target[cid] for label, cid in emap.items()}
    predicates = _levels(schema, "predicate_levels")
    source_cats = predicates[source_predicate]["categories"]
    target_cats = predicates[target_predicate]["categories"]
    for cats in (source_cats, target_cats):
        members = [member for cat in cats for member in cat["fine_members"]]
        if len(members) != len(set(members)) or any(not cat["fine_members"] for cat in cats):
            raise ValueError("Predicates are not a positive-label partition")
    if {x for c in source_cats for x in c["fine_members"]} != {x for c in target_cats for x in c["fine_members"]}:
        raise ValueError("Predicate populations differ")
    pmap = {}
    for cat in source_cats:
        matches = [t["label"] for t in target_cats if set(cat["fine_members"]) <= set(t["fine_members"])]
        if len(matches) != 1:
            raise ValueError("Unsupported finer or incompatible predicate projection")
        pmap[cat["label"]] = matches[0]
    return emap, pmap


def project_target(target, maps):
    emap, pmap = maps
    return {"entity_a_type": emap[target["entity_a_type"]],
            "entity_b_type": emap[target["entity_b_type"]],
            "relations": sorted({pmap[label] for label in target["relations"]})}


def adapt_prediction(row, group, entity_labels, predicate_labels):
    """A/B generated strings and C decoded heads share this final schema validator."""
    if group not in GROUPS:
        raise ValueError("Not a formal experimental group")
    result = {key: row[key] for key in ("example_id", "request_id", "condition_id", "candidate_id", "entity_a_id", "entity_b_id", "source_sha256") if key in row}
    example_id(result)
    status = row.get("status")
    if status in ("missing_prediction", "runtime_failure", "execution_failure", "incomplete_output", "parse_failure", "invalid_label_or_shape", "duplicate_prediction", "identity_mismatch"):
        return {**result, "status": status, "prediction": None, "reason": row.get("reason")}
    if "raw_output" in row and "prediction" not in row:
        parsed = parse_output(row["raw_output"], entity_labels, predicate_labels,
                              execution_status=row.get("execution_status", "completed"),
                              complete=row.get("output_complete", True))
        return {**result, **parsed}
    if status not in (None, "completed", "valid", *VALID):
        return {**result, "status": "execution_failure", "prediction": None, "reason": "unknown_execution_status"}
    try:
        value = validate_target(row.get("prediction"), entity_labels, predicate_labels)
    except ValueError as error:
        return {**result, "status": "invalid_label_or_shape", "prediction": None, "reason": str(error)}
    actual = "valid_positive" if value["relations"] else "valid_negative"
    if status in VALID and status != actual:
        return {**result, "status": "invalid_label_or_shape", "prediction": None, "reason": "status_value_disagreement"}
    return {**result, "status": actual, "prediction": value}


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "support": tp + fn,
            "precision": p, "recall": r, "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0}


def set_metrics(pairs, labels):
    counts = {label: collections.Counter() for label in labels}
    for truth, predicted in pairs:
        for label in truth | predicted:
            if label not in counts:
                raise ValueError("Unknown metric label")
            counts[label]["tp" if label in truth & predicted else "fn" if label in truth else "fp"] += 1
    per_class = {str(label): prf(ct["tp"], ct["fp"], ct["fn"]) for label, ct in counts.items()}
    total = {key: sum(ct[key] for ct in counts.values()) for key in ("tp", "fp", "fn")}
    def mean(rows):
        return {key: sum(row[key] for row in rows) / len(rows) if rows else None for key in ("precision", "recall", "f1")}
    return {"micro": prf(**total), "macro_all_permitted": mean(list(per_class.values())),
            "macro_gold_supported": mean([v for v in per_class.values() if v["support"]]), "per_class": per_class}


def _unit(row):
    return (row.get("dataset"), row["document_id"], row.get("candidate_id", example_id(row)), row.get("source_sha256"))


def normalise_prediction(row, raw, group, entity_labels, predicate_labels):
    """Apply the shared input-identity and undirected-endpoint policy."""
    raw = dict(raw)
    identity_bad = any(key in raw and key in row and raw[key] != row[key] for key in ("condition_id", "candidate_id", "source_sha256"))
    if "entity_a_id" in raw or "entity_b_id" in raw:
        expected = (row.get("entity_a_id"), row.get("entity_b_id"))
        actual = (raw.get("entity_a_id"), raw.get("entity_b_id"))
        if actual == expected[::-1] and expected[0] != expected[1] and isinstance(raw.get("prediction"), dict):
            value = dict(raw["prediction"])
            value["entity_a_type"], value["entity_b_type"] = value.get("entity_b_type"), value.get("entity_a_type")
            raw["prediction"] = value
        elif actual != expected:
            identity_bad = True
    return {"status": "identity_mismatch", "prediction": None} if identity_bad else adapt_prediction(raw, group, entity_labels, predicate_labels)


def evaluate_condition(gold_rows, prediction_rows, schema, entity_level, predicate_level, *, group="A", common_level=None):
    """Score one condition/split. Unknown/duplicate outputs invalidate acceptance.

    A duplicate example has no accepted prediction; it is not arbitrarily reduced
    to first/last output. Extra predictions are recorded and invalidate coverage.
    Native BioRED relation labels are undirected, but entity types belong to the
    fixed source-offset ordered A/B arguments. Explicit reversed endpoint records
    are normalized by swapping their entity-type fields before validation.
    """
    gold_rows = list(gold_rows)
    prediction_rows = list(prediction_rows)
    gold = {example_id(row): row for row in gold_rows}
    if len(gold) != len(gold_rows) or not gold:
        raise ValueError("Empty or duplicated gold population")
    if len({_unit(row) for row in gold_rows}) != len(gold):
        raise ValueError("Duplicate canonical candidate unit")
    bindings = {(row.get("condition_id"), row.get("dataset"), row.get("split")) for row in gold_rows}
    if len(bindings) != 1:
        raise ValueError("Evaluation requires one condition and dataset split")
    entity_labels, predicate_labels = vocabularies(schema, entity_level, predicate_level)
    source_e, source_p = entity_level, predicate_level
    maps = None
    if common_level is not None:
        entity_level, predicate_level = common_level
        maps = projection_maps(schema, source_e, entity_level, source_p, predicate_level)
    scored_entities, scored_predicates = vocabularies(schema, entity_level, predicate_level)
    by_id = collections.defaultdict(list)
    malformed_records = 0
    for row in prediction_rows:
        try:
            by_id[example_id(row)].append(row)
        except (ValueError, TypeError):
            malformed_records += 1
    extras = sorted(set(by_id) - set(gold))
    statuses = collections.Counter()
    reasons = collections.Counter()
    entity_pairs, relation_pairs, existence_pairs, strict_pairs = [], [], [], []
    doc_entities = collections.defaultdict(list)
    documents = collections.defaultdict(lambda: {"expected": 0, "valid": 0, "strict": collections.Counter(), "predicates": collections.Counter(), "existence": collections.Counter(), "typing_correct": 0, "typing_total": 0, "units": []})
    exact = 0
    pair_types = 0
    errors = collections.Counter()
    for rid, row in gold.items():
        target = validate_target(row["target"], entity_labels, predicate_labels)
        rows = by_id.get(rid, [])
        if not rows:
            output = {"status": "missing_prediction", "prediction": None}
        elif len(rows) > 1:
            output = {"status": "duplicate_prediction", "prediction": None}
        else:
            output = normalise_prediction(row, rows[0], group, entity_labels, predicate_labels)
        statuses[output["status"]] += 1
        if output.get("reason"):
            reasons[output["reason"]] += 1
        value = output["prediction"] if output["status"] in VALID else None
        if maps:
            target = project_target(target, maps)
            value = project_target(value, maps) if value is not None else None
        truth = set(target["relations"])
        predicted = set(value["relations"]) if value is not None else set()
        gstrict = {(target["entity_a_type"], target["entity_b_type"], label) for label in truth}
        pstrict = {(value["entity_a_type"], value["entity_b_type"], label) for label in predicted} if value is not None else set()
        relation_pairs.append((truth, predicted))
        strict_pairs.append((gstrict, pstrict))
        ge, pe = ({"relation"} if truth else set()), ({"relation"} if predicted else set())
        existence_pairs.append((ge, pe))
        doc_key = canonical([row.get("dataset"), row["document_id"]])
        doc = documents[doc_key]
        doc["expected"] += 1
        doc["valid"] += value is not None
        doc["units"].append(digest(_unit(row)))
        for name, (gs, ps) in (("strict", (gstrict, pstrict)), ("predicates", (truth, predicted)), ("existence", (ge, pe))):
            doc[name].update(tp=len(gs & ps), fp=len(ps - gs), fn=len(gs - ps))
        all_types = value is not None and all(target[k] == value[k] for k in ("entity_a_type", "entity_b_type"))
        pair_types += all_types
        exact += value is not None and target == value
        for side in ("a", "b"):
            truth_type = target["entity_" + side + "_type"]
            predicted_type = value["entity_" + side + "_type"] if value is not None else None
            entity_pairs.append(({truth_type}, {predicted_type} if predicted_type is not None else set()))
            doc["typing_correct"] += truth_type == predicted_type
            doc["typing_total"] += 1
            eid = row.get("entity_" + side + "_id", (rid, side))
            doc_entities[(doc_key, str(eid))].append((truth_type, predicted_type))
        if value is None:
            errors["invalid_or_missing"] += 1
        else:
            errors["valid_empty"] += not predicted
            errors["typing_error"] += not all_types
            errors["relation_false_positive"] += bool(predicted - truth)
            errors["relation_false_negative"] += bool(truth - predicted)
            errors["predicate_substitution"] += bool(predicted - truth) and bool(truth - predicted)
            errors["strict_correct"] += target == value
    entity_aggregate = []
    abstentions = inconsistent = repeated = 0
    for values in doc_entities.values():
        truths = {t for t, _ in values}
        if len(truths) != 1:
            raise ValueError("Inconsistent gold entity type within a document")
        votes = collections.Counter(v for _, v in values if v is not None)
        maximum = max(votes.values(), default=0)
        winners = [v for v, count in votes.items() if count == maximum]
        guess = winners[0] if len(winners) == 1 else None
        abstentions += guess is None
        entity_aggregate.append((truths, {guess} if guess is not None else set()))
        if len(values) > 1:
            repeated += 1
            inconsistent += any(v is None for _, v in values) or len(votes) != 1
    strict_labels = set().union(*(g | p for g, p in strict_pairs))
    n = len(gold)
    valid = sum(statuses[s] for s in VALID)
    counts = {name: statuses[name] for name in ("missing_prediction", "duplicate_prediction", "parse_failure", "invalid_label_or_shape", "runtime_failure", "execution_failure", "incomplete_output", "identity_mismatch")}
    execution_complete = not extras and not malformed_records and not any(statuses[name] for name in (
        "missing_prediction", "duplicate_prediction", "identity_mismatch", "runtime_failure", "execution_failure"))
    model_invalid = sum(statuses[name] for name in ("parse_failure", "invalid_label_or_shape", "incomplete_output"))
    no_typing = len(scored_entities) == 1 and scored_entities[0] == "Entity"
    result = {
        "version": VERSION, "group": group, "condition_id": next(iter(bindings))[0],
        "schema_id": schema.get("schema_id"),
        "schema_sha256": digest(schema), "gold_rows_sha256": digest(gold_rows),
        "prediction_rows_sha256": digest(prediction_rows),
        "dataset": next(iter(bindings))[1], "split": next(iter(bindings))[2],
        "source_level": {"entity": source_e, "predicate": source_p},
        "comparison_space": {"entity": entity_level, "predicate": predicate_level},
        "evaluation_mode": "common" if maps else "native",
        "population_sha256": digest(sorted(digest(_unit(row)) for row in gold_rows)),
        "coverage": {"expected": n, "processed": sum(bool(by_id.get(rid)) for rid in gold), "valid": valid,
                     "invalid": n - valid - statuses["missing_prediction"], "valid_fraction": valid / n,
                     "model_invalid": model_invalid, "model_invalid_fraction": model_invalid / n,
                     **counts, "extra_prediction_examples": len(extras), "malformed_records": malformed_records,
                     "duplicate_records": sum(max(0, len(rows) - 1) for rows in by_id.values()),
                     "unknown_labels": reasons["invalid_entity_label"] + reasons["invalid_predicate_label"],
                     "schema_violations": statuses["invalid_label_or_shape"],
                     "execution_failures": statuses["runtime_failure"] + statuses["execution_failure"],
                     "statuses": dict(statuses), "invalid_reasons": dict(reasons),
                     "execution_complete": execution_complete,
                     "complete_and_valid": valid == n and not extras and not malformed_records},
        "metrics": {"entity_argument": None if no_typing else set_metrics(entity_pairs, scored_entities),
                    "document_entity": None if no_typing else {**set_metrics(entity_aggregate, scored_entities), "population": len(doc_entities), "abstentions": abstentions},
                    "entity_argument_accuracy": None if no_typing else sum(d["typing_correct"] for d in documents.values()) / (2 * n),
                    "pair_typing_accuracy": None if no_typing else pair_types / n,
                    "within_entity_consistency": None if no_typing or not repeated else 1 - inconsistent / repeated,
                    "relation_detection": set_metrics(existence_pairs, ["relation"]),
                    "predicate_classification": set_metrics(relation_pairs, scored_predicates),
                    "strict_assertion": set_metrics(strict_pairs, strict_labels)["micro"], "joint_exact_accuracy": exact / n},
        "error_decomposition": dict(errors), "per_document": dict(documents),
        "task_scope": {"given": ["candidate_pair", "all_target_mention_boundaries", "full_title_abstract"],
                       "predicted": ["entity_types", "relation_detection", "predicate_set"], "relation_directionality": "undirected_native_BioRED",
                       "entity_identification_metric": None, "end_to_end_ner_re_metric": None,
                       "strict_assertion_is_conditional_on_given_candidates": True},
        "failure_policy": "Fixed population; missing/invalid are abstentions, gold positives count as FN; valid [] is separately counted. No true-negative credit for missing outputs.",
    }
    return result


def evaluate_bundle(bundle_path, condition, predictions, split, *, common_level=None):
    """Consume the same indexed immutable data view as all three model tracks."""
    from schema_study.design.study_package import iter_examples
    manifest = json.loads(Path(bundle_path).read_text())
    if condition["schema_id"] != manifest["schema"]["schema_id"]:
        raise ValueError("Condition/schema binding differs")
    result = evaluate_condition(iter_examples(bundle_path, condition, split, include_target=True), predictions,
                                manifest["schema"], condition["entity_level"], condition["predicate_level"],
                                group=condition["group"], common_level=common_level)
    result["data_binding"] = {"bundle_manifest_sha256": hashlib.sha256(Path(bundle_path).read_bytes()).hexdigest(),
                              "database_sha256": manifest["database"]["sha256"],
                              "protocol_sha256": manifest["protocol_sha256"]}
    return result


def read_jsonl(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def read_predictions(path):
    """Read atomic model-output files or JSONL without hiding malformed records."""
    path = Path(path)
    if not path.is_dir():
        yield from read_jsonl(path)
        return
    if (path / "INCREMENTAL_PREDICTIONS.json").exists():
        from schema_study.preservation.prediction_storage import iter_incremental
        yield from iter_incremental(path)
        return
    if (path / "PACKED_PREDICTIONS.json").exists():
        from schema_study.preservation.prediction_storage import iter_packed
        yield from iter_packed(path)
        return
    for file in sorted(path.glob("*.json")):
        if file.name in {"identity.json", "completion.json", "prediction_snapshot.json", "resume_provenance.json"}:
            continue
        value = json.loads(file.read_text())
        if not isinstance(value, dict):
            raise ValueError("Non-object atomic prediction record: " + file.name)
        yield value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--gold", type=Path)
    source.add_argument("--bundle", type=Path)
    parser.add_argument("--condition", type=Path)
    parser.add_argument("--split")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--schema", type=Path)
    parser.add_argument("--group", choices=sorted(GROUPS))
    parser.add_argument("--entity-level")
    parser.add_argument("--predicate-level")
    parser.add_argument("--common-level", nargs=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.bundle:
        if not args.condition or not args.split:
            parser.error("--bundle requires --condition and --split")
        result = evaluate_bundle(args.bundle, json.loads(args.condition.read_text()), read_predictions(args.predictions), args.split, common_level=args.common_level)
    else:
        if not all((args.schema, args.group, args.entity_level, args.predicate_level)):
            parser.error("--gold requires --schema, --group, --entity-level and --predicate-level")
        result = evaluate_condition(read_jsonl(args.gold), read_predictions(args.predictions), json.loads(args.schema.read_text()), args.entity_level, args.predicate_level, group=args.group, common_level=args.common_level)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, sort_keys=True, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
