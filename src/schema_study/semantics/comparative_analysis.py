"""Weighted semantic analysis contracts; no evaluator calls or scientific inputs."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
import random

VERSION = "semantic-analysis-72/1"
GROUPS = ("A", "B", "C")
CAUTIONS = [
    "Cross-group differences are descriptive, not isolated causal architecture effects.",
    "Document resampling conditions on fitted models and the fixed selected sample.",
    "Unequal inclusion probabilities require weights; missing judgments are not zeros.",
    "Reference-versus-prediction comparisons are descriptive, not causal decomposition.",
]


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Finite numeric {name} required")
    return float(value)


def validate_occurrences(rows):
    """One row per frozen finding and condition, never per execution attempt."""
    seen = set()
    sources = {}
    for row in rows:
        if row["group"] not in GROUPS:
            raise ValueError("Unknown formal group")
        expected = f"formal-v2.{row['group']}.{row['entity_level']}.{row['predicate_level']}"
        if row["condition_id"] != expected:
            raise ValueError("Formal condition identity differs")
        if row["corpus"] not in ("biored", "bc8"):
            raise ValueError("Report final corpora separately")
        if not row["occurrence_id"] or not row["document_id"] or not row["stratum_id"] or not row["source_reference_hash"]:
            raise ValueError("Fixed source, stratum and document identities required")
        key = (row["corpus"], row["condition_id"], row["occurrence_id"])
        if key in seen:
            raise ValueError("Duplicate scientific occurrence; do not count execution retries")
        seen.add(key)
        pi = _number(row["inclusion_probability"], "inclusion probability")
        if not 0 < pi <= 1 or type(row["residual"]) is not bool:
            raise ValueError("Invalid inclusion probability or residual status")
        if row["assertion_present"] is not None and type(row["assertion_present"]) is not bool:
            raise ValueError("Assertion presence is true, false or unknown")
        denominator = row["source_denominator"]
        numerator = row["retained_atoms"]
        if denominator is not None and (type(denominator) is not int or denominator < 0):
            raise ValueError("Source denominator must be a nonnegative integer or unknown")
        if numerator is not None and (type(numerator) is not int or denominator is None or not 0 <= numerator <= denominator):
            raise ValueError("Retained count requires a known compatible denominator")
        if row["assertion_present"] is False and numerator not in (0, None):
            raise ValueError("Absent assertion cannot retain atoms")
        if row["assertion_present"] is None and numerator is not None:
            raise ValueError("Missing execution is not an absent assertion")
        for field in ("category_support", "relation_support"):
            value = row[field]
            if value is not None:
                if not 0 <= _number(value, field) <= 1 or row["assertion_present"] is not True:
                    raise ValueError("Conditional support needs an existing assertion")
        if (numerator is not None and row["assertion_present"] is True) or any(row[x] is not None for x in ("category_support", "relation_support")):
            if row.get("evaluator_accepted") is not True or not row.get("measurement_identity"):
                raise ValueError("Measured values require accepted evaluator provenance")
        source_key = (row["corpus"], row["occurrence_id"])
        signature = (row["document_id"], row["source_reference_hash"], denominator, row["stratum_id"], pi)
        if source_key in sources and sources[source_key] != signature:
            raise ValueError("Source denominator or sampling identity changed across conditions")
        sources[source_key] = signature
    return rows


def _summary(rows):
    """Hájek ratios and HT totals over the selected source-finding occurrences."""
    total_weight = sum(1 / r["inclusion_probability"] for r in rows)
    availability = defaultdict(float)
    known_d = known_n = unknown_judgment_d = 0.0
    conditional_d = conditional_n = 0.0
    unknown_source_weight = 0.0
    support = {key: [0.0, 0.0] for key in ("category_support", "relation_support")}
    for row in rows:
        w = 1 / row["inclusion_probability"]
        availability[str(row.get("source_status", "unavailable"))] += w
        for field in support:
            if row[field] is not None:
                support[field][0] += w * row[field]
                support[field][1] += w
        denominator = row["source_denominator"]
        if denominator is None:
            unknown_source_weight += w
            continue
        known_d += w * denominator
        retained = 0 if row["assertion_present"] is False else row["retained_atoms"]
        if retained is None:
            unknown_judgment_d += w * denominator
            continue
        known_n += w * retained
        if row["assertion_present"] is True:
            conditional_d += w * denominator
            conditional_n += w * retained
    bounds = [known_n / known_d, (known_n + unknown_judgment_d) / known_d] if known_d else None
    return {
        "occurrences": len(rows), "documents": len({r["document_id"] for r in rows}),
        "HT_source_occurrence_total": total_weight,
        "HT_known_source_atoms": known_d, "HT_observed_retained_atoms": known_n,
        "HT_unavailable_judgment_atoms": unknown_judgment_d,
        "HT_unknown_source_occurrences": unknown_source_weight,
        "source_availability_HT": dict(sorted(availability.items())),
        "assertion_presence_counts": dict(Counter(str(r["assertion_present"]) for r in rows)),
        "conditional_category_support": support["category_support"][0] / support["category_support"][1] if support["category_support"][1] else None,
        "conditional_relation_support": support["relation_support"][0] / support["relation_support"][1] if support["relation_support"][1] else None,
        "support_assessable_HT": {k: v[1] for k, v in support.items()},
        "conditional_completeness": conditional_n / conditional_d if conditional_d else None,
        "conditional_completeness_denominator_HT": conditional_d,
        "overall_retained_information_coverage": known_n / known_d if known_d and not unknown_judgment_d and not unknown_source_weight else None,
        "known_source_coverage_bounds": bounds,
        "bounds_scope": "known_source_denominator_only; unknown source atoms have no finite total bound",
        "all_selected_source_measurements_available": bool(rows) and not unknown_source_weight and not unknown_judgment_d,
        "final_population_estimate_status": "requires_external_complete_frame_acceptance",
        "estimator": "inverse-inclusion HT totals and Hájek ratios, not unweighted means",
    }


def weighted_semantic_estimates(rows):
    """Return corpus/condition and residual strata, retaining unknown outcomes."""
    validate_occurrences(rows)
    groups = defaultdict(list)
    for row in rows:
        groups[(row["corpus"], row["condition_id"])].append(row)
    return {"version": VERSION, "cautions": CAUTIONS, "results": [
        {"corpus": corpus, "condition_id": condition, "all": _summary(values),
         "residual": _summary([r for r in values if r["residual"]]),
         "non_residual": _summary([r for r in values if not r["residual"]])}
        for (corpus, condition), values in sorted(groups.items())]}


def validated_hierarchy_contract(schema):
    """Use the accepted Stage 7 projection checks, when integrated in its checkout."""
    from schema_study.analysis.condition_comparisons import hierarchy_edges
    return {"schema_sha256": _hash(schema), "validated_by": "formal_analysis_v2.hierarchy_edges",
            "entity_edges": hierarchy_edges(schema, "levels"),
            "predicate_edges": hierarchy_edges(schema, "predicate_levels")}


def paired_semantic_contrast(first, second, *, metric="overall_retained_information_coverage",
                             replicates=1000, seed=13, population_policy="exact",
                             hierarchy=None, axis=None):
    """Resample matched entire documents and recompute weighted ratios each draw."""
    validate_occurrences(first + second)
    if not first or not second or type(replicates) is not int or replicates < 1:
        raise ValueError("Nonempty paired populations and positive replicate count required")
    if len({r["condition_id"] for r in first}) != 1 or len({r["condition_id"] for r in second}) != 1:
        raise ValueError("Exactly one condition on each side required")
    if len({r["corpus"] for r in first + second}) != 1:
        raise ValueError("Cross-corpus pooling is not permitted")
    allowed_metrics = {"overall_retained_information_coverage", "conditional_completeness", "conditional_category_support", "conditional_relation_support"}
    if metric not in allowed_metrics or population_policy not in ("exact", "common_complete_documents"):
        raise ValueError("Unknown metric or population policy")
    if axis is not None:
        if axis not in ("entity", "predicate") or not hierarchy or hierarchy.get("validated_by") != "formal_analysis_v2.hierarchy_edges" or not hierarchy.get("schema_sha256"):
            raise ValueError("Accepted actual hierarchy contract required")
        field = axis + "_level"
        other = "predicate_level" if axis == "entity" else "entity_level"
        pair = (first[0][field], second[0][field])
        if pair not in [tuple(x) for x in hierarchy[axis + "_edges"]] or first[0][other] != second[0][other] or first[0]["group"] != second[0]["group"]:
            raise ValueError("Contrast is not a controlled accepted coarse-to-fine edge")
    by_doc = []
    for side in (first, second):
        mapping = defaultdict(list)
        for row in side:
            mapping[row["document_id"]].append(row)
        by_doc.append(mapping)
    matched = sorted(d for d in set(by_doc[0]) & set(by_doc[1])
                     if {r["occurrence_id"] for r in by_doc[0][d]} == {r["occurrence_id"] for r in by_doc[1][d]})
    if not matched or (population_policy == "exact" and any(set(matched) != set(side) for side in by_doc)):
        raise ValueError("Different source occurrences; use an explicit whole-document intersection")
    def effect(documents):
        scores = [_summary([r for d in documents for r in side[d]])[metric] for side in by_doc]
        return scores[1] - scores[0] if all(s is not None for s in scores) else None
    estimate = effect(matched)
    rng = random.Random(seed)
    draws = [effect(rng.choices(matched, k=len(matched))) for _ in range(replicates)] if estimate is not None else []
    valid = sorted(x for x in draws if x is not None)
    interval = None
    if valid and len(valid) == replicates:
        interval = [valid[int(.025 * (len(valid) - 1))], valid[int(.975 * (len(valid) - 1))]]
    return {"estimate_second_minus_first": estimate, "ci95_percentile": interval,
            "status": "available" if estimate is not None else "unavailable",
            "matched_documents": len(matched), "excluded_documents": [len(s) - len(matched) for s in by_doc],
            "population_policy": population_policy, "metric": metric,
            "requested_replicates": replicates, "unavailable_replicates": replicates - len(valid) if draws else 0,
            "resampling_unit": "whole_document", "inclusion_weights_retained": True,
            "uncertainty_scope": "conditional on selected sample and fitted models; not exact stratified finite-population design variance",
            "hierarchy": hierarchy if axis else None, "axis": axis, "cautions": CAUTIONS}


def fit_certainty_recall_glm(rows):
    """Fit a weighted binomial GLM with an explicit document-cluster sandwich.

    This is an extraction-recall association on accepted single-sentence sources.
    It is not an evaluator fit, certainty calibration or a causal model.
    """
    import numpy as np
    import pandas as pd
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    import statsmodels
    selected = []
    excluded = Counter()
    identities = {}
    seen = set()
    matrix = defaultdict(set)
    occurrence_slots = defaultdict(set)
    for row in rows:
        matrix[row["group"]].add((row["entity_level"], row["predicate_level"]))
        occurrence_slots[(row["corpus"], row["occurrence_id"])].add(row["condition_id"])
    if set(matrix) != set(GROUPS) or any(len(matrix[g]) != 24 for g in GROUPS) or any(matrix[g] != matrix["A"] for g in GROUPS):
        raise ValueError("Fixed matched 24-cell matrix in each group required")
    if any(len(slots) != 72 for slots in occurrence_slots.values()):
        raise ValueError("All 72 slots must be explicit, including unavailable execution")
    for row in rows:
        if row["group"] not in GROUPS or row["condition_id"] != f"formal-v2.{row['group']}.{row['entity_level']}.{row['predicate_level']}":
            raise ValueError("Invalid formal condition")
        key = (row["corpus"], row["condition_id"], row["occurrence_id"])
        if key in seen:
            raise ValueError("Duplicate scientific occurrence")
        seen.add(key)
        if row.get("source_accepted") is not True or row.get("finding_sentence_count") != 1:
            excluded["source_not_accepted_single_sentence"] += 1
            continue
        if row.get("certainty") is None:
            excluded["certainty_unavailable"] += 1
            continue
        if row.get("extracted") is None:
            excluded["extraction_execution_unavailable"] += 1
            continue
        certainty = _number(row["certainty"], "raw certainty")
        pi = _number(row["inclusion_probability"], "inclusion probability")
        if not 0 < pi <= 1 or type(row["extracted"]) is not int or row["extracted"] not in (0, 1):
            raise ValueError("Binary recall and valid inclusion probability required")
        identity = (row["document_id"], row["source_reference_hash"], certainty, pi)
        source_key = (row["corpus"], row["occurrence_id"])
        if source_key in identities and identities[source_key] != identity:
            raise ValueError("Source certainty or sample identity differs across conditions")
        identities[source_key] = identity
        selected.append({**row, "certainty": certainty, "sample_weight": 1 / pi})
    if not selected or len({r["corpus"] for r in selected}) != 1:
        raise ValueError("Fit one nonempty corpus at a time")
    frame = pd.DataFrame(selected)
    if set(frame["group"]) != set(GROUPS):
        raise ValueError("All three groups are required for the three-group GLM")
    formula = "extracted ~ certainty * C(group) + C(entity_level) + C(predicate_level)"
    model = smf.glm(formula, data=frame, family=sm.families.Binomial(), freq_weights=frame["sample_weight"])
    fitted = model.fit(maxiter=100)
    x, y = model.exog, model.endog
    w = frame["sample_weight"].to_numpy()
    mu = np.asarray(fitted.predict())
    n, p = x.shape
    if not fitted.converged or not np.isfinite(fitted.params).all() or np.linalg.matrix_rank(x) != p:
        raise ValueError("GLM failed convergence or full-rank verification")
    clusters = frame["document_id"].astype(str).to_numpy()
    unique = sorted(set(clusters))
    if len(unique) <= p or n <= p:
        raise ValueError("Insufficient document clusters for the specified GLM")
    scores = x * (w * (y - mu))[:, None]
    cluster_scores = np.stack([scores[clusters == name].sum(axis=0) for name in unique])
    bread = x.T @ (x * (w * mu * (1 - mu))[:, None])
    inverse = np.linalg.inv(bread)
    correction = len(unique) / (len(unique) - 1) * (n - 1) / (n - p)
    covariance = correction * inverse @ (cluster_scores.T @ cluster_scores) @ inverse
    se = np.sqrt(np.diag(covariance))
    if not np.isfinite(covariance).all() or not np.isfinite(se).all() or (se <= 0).any():
        raise ValueError("Nonfinite or degenerate cluster covariance")
    return {"version": VERSION, "formula": formula, "corpus": selected[0]["corpus"],
            "coefficient_names": list(model.exog_names), "coefficients": fitted.params.tolist(),
            "cluster_robust_standard_errors": se.tolist(), "cluster_robust_covariance": covariance.tolist(),
            "covariance": "document-cluster sandwich from inverse-inclusion weighted binomial scores; CR1 finite-sample factor",
            "documents": len(unique), "rows": n, "excluded_counts": dict(excluded),
            "converged": True, "certainty_clipped": False,
            "scope": "accepted single-sentence subset; conditional extraction-recall association; not population causal effect",
            "selection_limitations": "source availability, certainty availability and observed execution restrict the estimand",
            "sampling_variance": "cluster robust descriptive association; not an exact survey-design variance estimator",
            "versions": {"statsmodels": statsmodels.__version__, "numpy": np.__version__, "pandas": pd.__version__},
            "synthetic": all(r.get("synthetic") is True for r in selected), "cautions": CAUTIONS}


def synthetic_glm_verification():
    """Actually fit 72 categorical cells on bounded, nonseparated synthetic data."""
    rng = random.Random(13072)
    rows = []
    for doc in range(48):
        certainty = 1 + (doc % 12) * .5  # Includes a valid raw score above six.
        document_effect = rng.uniform(-.35, .35)
        for group_index, group in enumerate(GROUPS):
            for entity in range(6):
                for predicate in range(4):
                    eta = -.8 + .15 * certainty + .1 * group_index - .04 * entity + .03 * predicate + document_effect
                    rows.append({"corpus": "biored", "document_id": f"synthetic-doc-{doc}",
                                 "occurrence_id": f"synthetic-finding-{doc}", "group": group,
                                 "condition_id": f"formal-v2.{group}.E{entity}.P{predicate}",
                                 "entity_level": f"E{entity}", "predicate_level": f"P{predicate}",
                                 "source_reference_hash": f"synthetic-source-{doc}",
                                 "source_accepted": True, "finding_sentence_count": 1,
                                 "certainty": certainty, "inclusion_probability": 1 if doc % 2 else .5,
                                 "extracted": int(rng.random() < 1 / (1 + math.exp(-eta))), "synthetic": True})
    result = fit_certainty_recall_glm(rows)
    result.update({"verification": "actual synthetic fit only; no scientific result", "conditions": 72,
                   "synthetic_input_hash": _hash(rows), "neural_execution": False})
    return result

# Frozen callers retain these names; the implementation is shared.
stage7_hierarchy_contract = validated_hierarchy_contract
