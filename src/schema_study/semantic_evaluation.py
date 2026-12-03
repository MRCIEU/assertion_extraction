"""Model-free contracts for the isolated post-prediction evaluation programme.

No imports of model libraries, network clients, schedulers, or old controllers.
The graph calculation follows Dejl et al. (2026), section 3.1. Neural judgments
are supplied explicitly; synthetic judgments do not validate an evaluator.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections import Counter
from pathlib import Path

from schema_study.semantic_measures import support_distribution

VERSION = "post_prediction_semantics_v1"
CERTAINTY_PROTOCOL = {
    "method": "pei_jurgens_2021_sentence_level",
    "model_id": "pedropei/sentence-level-certainty",
    "revision": "57bb19e0804a77689ca02f2b1d408d162413cdc2",
    "output": "raw_single_regression_logit",
    "annotation_scale": [1, 6],
    "activation": "none",
    "max_length": 60,
    "padding": "right_to_60",
    "truncation": True,
    "attention_mask": "omitted_as_in_official_predictor",
    "input": "exact_sentence_text",
    "implementation": "Jiaxin-Pei/certainty-estimator:predict_certainty.py",
    "implementation_revision": "97a130cdb016039b402b27984276a61c92c9b5a6",
    "implementation_sha256": "c0276b42db2a3a700641da60b50d67b3ac0ccec96adf7260974f6ee8e9a66d0d",
    "execution_authorised": False,
}
NLI_PROTOCOL = {
    "method": "dusek_kasner_2020_directional_nli_application",
    "model_id": "FacebookAI/roberta-large-mnli",
    "revision": "2a8f12d27941090092df78e4ba6f0928eb5eac98",
    "labels": ["contradiction", "neutral", "entailment"],
    "decision": "argmax_ties_unassessable",
    "max_length": 512,
    "truncation": False,
    "pair_encoding": "native_tokenizer_pair_with_special_tokens",
    "execution_authorised": False,
    "application_validated": False,
    "reference_implementation_revision": "34f304afead25d28c49be6a1cfe6d82bc5e45f29",
}
ATOM_PROTOCOL = {
    "method": "dejl_2026_section_3_1",
    "steps": ["extract", "revise_self_contained_atoms", "filter_source_relevance", "nli_graph", "scc_coverage"],
    "relevance_scale": [1, 5],
    "relevance_threshold": 3.5,
    "relevance_query": "schema_independent_relationship_between_named_pair",
    "source_summarisation": False,
    "decomposer_model_revision": None,
    "prompt_bundle_sha256": None,
    "official_implementation": "not_located_in_verified_public_sources",
    "execution_authorised": False,
    "status": "awaiting_pinned_decomposition_implementation_and_approval",
}


def stable_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def cache_key(stage: str, inputs: dict, protocol: dict) -> str:
    """Content identity excludes condition names; exact scientific inputs remain."""
    if not stage or not inputs or not protocol:
        raise ValueError("Cache identities require stage, inputs and a versioned protocol")
    return stable_hash({"version": VERSION, "stage": stage, "inputs": inputs, "protocol": protocol})


class MeasurementCache:
    """Private, immutable SQLite results; concurrent inserts cannot overwrite."""
    def __init__(self, path: Path):
        self.connection = sqlite3.connect(str(path), timeout=30)
        self.connection.execute("CREATE TABLE IF NOT EXISTS measurements (key TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        self.connection.commit()

    def get(self, key: str):
        row = self.connection.execute("SELECT payload FROM measurements WHERE key = ?", (key,)).fetchone()
        return None if row is None else json.loads(row[0])

    def put(self, key: str, value: dict):
        payload = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
        with self.connection:
            self.connection.execute("INSERT OR IGNORE INTO measurements VALUES (?, ?)", (key, payload))
            stored = self.connection.execute("SELECT payload FROM measurements WHERE key = ?", (key,)).fetchone()[0]
            if stored != payload:
                raise ValueError("Conflicting cached result; use a new protocol identity")

    def close(self):
        self.connection.close()


def certainty_requests(sentences: list[dict]) -> dict:
    """One inference input per exact sentence; all occurrences remain linked."""
    inputs = {}
    links = []
    for sentence in sentences:
        text = sentence["text"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Empty sentence")
        key = cache_key("sentence_certainty", {"text": text}, CERTAINTY_PROTOCOL)
        inputs.setdefault(key, {"cache_key": key, "text": text, "protocol": CERTAINTY_PROTOCOL,
                                "status": "pending_separate_execution_approval"})
        links.append({"sentence_id": sentence["sentence_id"], "document_id": sentence["document_id"],
                      "source_version": sentence["source_version"], "cache_key": key})
    return {"requests": list(inputs.values()), "occurrences": links}


def certainty_encoding(text: str, tokenizer) -> dict:
    """Prepare official 60-token encoding with an explicitly supplied tokenizer.

    This helper loads nothing. Full-length counts expose the official truncation;
    the output must never be described as a full-sentence score when truncated.
    """
    full = tokenizer.encode(text, add_special_tokens=True, truncation=False)
    ids = tokenizer.encode(text, add_special_tokens=True, max_length=60, truncation=True)
    if len(ids) > 60 or tokenizer.pad_token_id is None:
        raise ValueError("Tokenizer violates certainty preprocessing contract")
    return {"input_ids": ids + [tokenizer.pad_token_id] * (60 - len(ids)),
            "full_token_count": len(full), "truncated": len(full) > 60,
            "attention_mask_supplied": False}


def certainty_result(request: dict, raw_value: float, *, full_token_count: int) -> dict:
    if request.get("protocol") != CERTAINTY_PROTOCOL or not request.get("cache_key"):
        raise ValueError("Certainty protocol mismatch")
    if request["cache_key"] != cache_key("sentence_certainty", {"text": request["text"]}, CERTAINTY_PROTOCOL):
        raise ValueError("Certainty input hash mismatch")
    if isinstance(raw_value, bool) or not math.isfinite(float(raw_value)):
        raise ValueError("Expected one finite raw regression output")
    if type(full_token_count) is not int or full_token_count < 1:
        raise ValueError("Full token count required")
    value = float(raw_value)
    return {"cache_key": request["cache_key"], "value": value, "scale": "raw_score_1_to_6",
            "outside_annotation_range": not 1 <= value <= 6, "clipped": False,
            "full_token_count": full_token_count, "truncated": full_token_count > 60,
            "unit": "sentence", "finding_certainty": None, "biological_truth_probability": False}


def nli_request(premise: str, hypothesis: str, *, protocol: dict | None = None) -> dict:
    protocol = NLI_PROTOCOL if protocol is None else protocol
    if not premise.strip() or not hypothesis.strip():
        raise ValueError("NLI requires an existing premise and hypothesis")
    if not protocol.get("revision") or protocol.get("truncation") is not False:
        raise ValueError("Pinned, non-truncating protocol required")
    content = {"premise": premise, "hypothesis": hypothesis}
    return dict(content, cache_key=cache_key("nli", content, protocol), protocol=protocol,
                status="pending_token_length_check_and_execution_approval")


def nli_result(probabilities: dict) -> dict:
    if set(probabilities) != {"entailment", "neutral", "contradiction"}:
        raise ValueError("All three named NLI probabilities are required")
    result = support_distribution(**probabilities)
    if result["status"] != "assessable":
        return dict(result, label=None)
    best = max(probabilities.values())
    labels = [label for label, score in probabilities.items() if score == best]
    return dict(result, status="assessable" if len(labels) == 1 else "unassessable_tie",
                label=labels[0] if len(labels) == 1 else None)


def atomic_pair_plan(source_atoms: list[dict], assertion_atoms: list[dict], *, protocol=None) -> list[dict]:
    """Dejl edges: C->C (no self), C->R, R->C, never R->R."""
    atoms = source_atoms + assertion_atoms
    _unique_atoms(atoms)
    c = {row["atom_id"] for row in source_atoms}
    rows = []
    for left in atoms:
        for right in atoms:
            a, b = left["atom_id"], right["atom_id"]
            if a == b or (a not in c and b not in c):
                continue
            request = nli_request(left["text"], right["text"], protocol=protocol)
            rows.append(dict(request, premise_atom_id=a, hypothesis_atom_id=b))
    return rows


def _unique_atoms(atoms):
    ids = [a["atom_id"] for a in atoms]
    if len(set(ids)) != len(ids) or any(not i for i in ids):
        raise ValueError("Atom identities must be nonempty and unique")
    if any(not isinstance(a.get("text"), str) or not a["text"].strip() for a in atoms):
        raise ValueError("Atom text missing")


def validate_atomic_source(document_text: str, atoms: list[dict], *, query: str, protocol: dict) -> list[dict]:
    """Accept a frozen decomposition with provenance, never infer atoms by regex.

    Quotation alignment is structural validation, not proof of atomicity or NLI.
    Scores use Dejl's 1..5 relevance scale; query is fixed before predictions.
    """
    if not query.strip() or not protocol.get("decomposer_model_revision") or not protocol.get("prompt_bundle_sha256"):
        raise ValueError("A pinned decomposer, prompt bundle and query are required")
    _unique_atoms(atoms)
    accepted = []
    for atom in atoms:
        score = atom.get("relevance_score")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not 1 <= score <= 5:
            raise ValueError("Invalid relevance score")
        spans = atom.get("source_spans", [])
        if not spans:
            raise ValueError("Source atoms require original source spans")
        for span in spans:
            if (len(span) != 2 or any(type(i) is not int for i in span)
                    or not 0 <= span[0] < span[1] <= len(document_text)):
                raise ValueError("Invalid source atom span")
        if atom.get("revision_status") != "self_contained" or not atom.get("decomposition_id"):
            raise ValueError("Atom revision/provenance missing")
        if score >= protocol.get("relevance_threshold", 3.5):
            accepted.append(dict(atom, query_hash=stable_hash(query), source_hash=stable_hash(document_text)))
    return accepted


def graph_completeness(source_atoms: list[dict], assertion_atoms: list[dict], judgments: list[dict]) -> dict:
    """Reproduce Dejl SCC/reachability coverage, retaining non-entailment labels.

    A missing edge decision makes the graph incomplete, not a negative result.
    This is the published graph calculation with externally supplied judgments,
    not a claim that RoBERTa reproduces the paper's LLM atom-pair judgments.
    """
    atoms = source_atoms + assertion_atoms
    _unique_atoms(atoms)
    c = {a["atom_id"] for a in source_atoms}
    r = {a["atom_id"] for a in assertion_atoms}
    nodes = c | r
    expected = {(a, b) for a in nodes for b in nodes if a != b and (a in c or b in c)}
    observed = {}
    for row in judgments:
        pair = (row["premise_atom_id"], row["hypothesis_atom_id"])
        if pair not in expected or pair in observed:
            raise ValueError("Unexpected or duplicate graph judgment")
        if row.get("label") not in {"entailment", "neutral", "contradiction", None}:
            raise ValueError("Unknown NLI label")
        observed[pair] = row.get("label")
    counts = dict(Counter(label or "unassessable" for label in observed.values()))
    base = {"method": "dejl_2026_scc_reachability", "n_source_atoms": len(c),
            "n_assertion_atoms": len(r), "label_counts": counts,
            "n_expected_edges": len(expected), "n_returned_edges": len(observed)}
    if set(observed) != expected or any(v is None for v in observed.values()):
        return dict(base, status="incomplete_judgments", score=None)
    if not c:
        return dict(base, status="no_relevant_source_propositions", score=None, denominator=0)
    adjacency = {a: set() for a in nodes}
    for (a, b), label in observed.items():
        if label == "entailment":
            adjacency[a].add(b)
    # Bounded per-finding graphs; iterative traversal avoids recursion limits.
    reach = {}
    for a in sorted(nodes):
        seen, todo = {a}, [a]
        while todo:
            current = todo.pop()
            for b in adjacency[current] - seen:
                seen.add(b)
                todo.append(b)
        reach[a] = seen
    components = []
    remaining = set(nodes)
    while remaining:
        a = min(remaining)
        component = {b for b in remaining if b in reach[a] and a in reach[b]}
        components.append(component)
        remaining -= component
    contexts = [part for part in components if part & c]
    covered, uncovered = [], []
    for part in contexts:
        # Contextual atoms take precedence, matching the paper. Mode breaks ties
        # by text, then stable identity; this affects display only, not the score.
        candidates = [a for a in source_atoms if a["atom_id"] in part]
        frequency = Counter(a["text"] for a in candidates)
        representative = min(candidates, key=lambda a: (-frequency[a["text"]], a["text"], a["atom_id"]))["atom_id"]
        row = {"representative": representative, "members": sorted(part)}
        (covered if any(part & reach[a] for a in r) else uncovered).append(row)
    basis = [part for part in uncovered if not any(
        part is not other and part["representative"] in reach[other["representative"]]
        for other in uncovered)]
    return dict(base, status="assessable", score=len(covered) / len(contexts),
                denominator=len(contexts), covered=covered, uncovered=uncovered, uncovered_basis=basis)


def assertion_support(atom_judgments: list[dict], *, assertion_exists: bool) -> dict:
    """Proportion of assertion atoms entailed by the complete localised finding.

    This atomic aggregation applies the directional NLI idea to this task; it is
    not the original Dušek/Kasner four-way instance classifier. Unknown judgments
    retain their denominator and yield bounds, never a favourable complete score.
    """
    if not assertion_exists:
        if atom_judgments:
            raise ValueError("No assertion can have atom judgments")
        return {"status": "no_assertion", "score": None, "denominator": 0}
    ids = [row["atom_id"] for row in atom_judgments]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate assertion atoms")
    counts = Counter(row.get("label") or "unassessable" for row in atom_judgments)
    if set(counts) - {"entailment", "neutral", "contradiction", "unassessable"}:
        raise ValueError("Unknown NLI label")
    n, unknown = len(ids), counts["unassessable"]
    return {"status": "assessable" if n and not unknown else "unassessable",
            "score": counts["entailment"] / n if n and not unknown else None,
            "denominator": n, "counts": dict(counts),
            "bounds": [counts["entailment"] / n, (counts["entailment"] + unknown) / n] if n else None}


def evaluation_population(reference_findings: list[dict], predictions: list[dict], expected: list[dict]) -> dict:
    """Join on candidate/condition, not reference predicate or positive gold status.

    The neutral interchange ledger accepts Stage 4A through an explicit field
    adapter. It never guesses paths/field meanings from an unfinished ledger.
    """
    required = {"candidate_id", "condition_id", "source_version", "schema_hash", "status", "relations", "prediction_id"}
    indexed = {}
    for row in predictions:
        if not required <= set(row):
            raise ValueError("Prediction ledger fields missing")
        key = (row["candidate_id"], row["condition_id"])
        if key in indexed:
            raise ValueError("Duplicate candidate/condition; resolve retries upstream")
        if row["status"] not in {"valid", "missing", "invalid", "failed"}:
            raise ValueError("Unknown prediction status")
        if not isinstance(row["relations"], list) or len(row["relations"]) != len(set(row["relations"])):
            raise ValueError("Relations must be a unique list")
        if any(not isinstance(x, str) or not x or x in {"NO_RELATION", "No_Relation"} for x in row["relations"]):
            raise ValueError("Use an empty list for no positive assertion")
        indexed[key] = row
    reference = {}
    finding_ids = set()
    for row in reference_findings:
        if row["finding_id"] in finding_ids:
            raise ValueError("Duplicate reference finding")
        finding_ids.add(row["finding_id"])
        reference.setdefault(row["candidate_id"], []).append(row)
    out, seen = [], set()
    for item in expected:
        key = (item["candidate_id"], item["condition_id"])
        if key in seen:
            raise ValueError("Duplicate expected ledger slot")
        seen.add(key)
        prediction = indexed.get(key)
        if prediction and any(prediction[k] != item[k] for k in ("source_version", "schema_hash")):
            raise ValueError("Ledger source/schema mismatch")
        refs = reference.get(item["candidate_id"], [])
        if any(r["source_version"] != item["source_version"] for r in refs):
            raise ValueError("Reference source mismatch")
        status = prediction["status"] if prediction else "missing"
        positive = status == "valid" and bool(prediction["relations"])
        out.append(dict(item, prediction_id=prediction["prediction_id"] if prediction else None,
                        prediction_status=status, positive_assertion=positive,
                        reference_finding_ids=[r["finding_id"] for r in refs],
                        reference_localisation_statuses={r["finding_id"]: r.get("status", "not_localised") for r in refs},
                        comparison_status="candidate_matched_findings" if positive and refs else
                        "prediction_without_reference_annotation" if positive else
                        "no_positive_assertion" if status == "valid" else status,
                        semantic_support=None, conditional_completeness=None))
    if set(indexed) - seen:
        raise ValueError("Predictions outside the declared population")
    if set(reference) - {item["candidate_id"] for item in expected}:
        raise ValueError("Eligible reference findings absent from expected population")
    return {"rows": out, "n_expected": len(expected),
            "n_reference_findings": len(reference_findings),
            "n_predicted_positive": sum(x["positive_assertion"] for x in out),
            "missing_invalid_retained": True}


def coverage_summary(findings: list[dict]) -> dict:
    """Separate matched-only completeness from all eligible finding coverage.

    Rows contain source proposition denominator, covered count, and assertion
    presence. Unavailable evidence has no invented atom denominator. Missing
    assertions retain known source denominators with zero retained information.
    """
    seen = set()
    covered = denominator = matched_covered = matched_denominator = unknown = 0
    for row in findings:
        identity = row["finding_id"]
        if identity in seen:
            raise ValueError("Summarise one condition at a time without duplicate findings")
        seen.add(identity)
        if row.get("denominator") is None:
            unknown += 1
            continue
        n, k = row["denominator"], row.get("covered")
        if type(n) is not int or n < 0 or type(k) is not int or not 0 <= k <= n:
            raise ValueError("Invalid coverage counts")
        if not row["assertion_exists"] and k:
            raise ValueError("Missing assertions cannot retain propositions")
        denominator += n
        covered += k
        if row["assertion_exists"]:
            matched_denominator += n
            matched_covered += k
    return {"n_eligible_findings": len(findings), "n_unknown_denominator": unknown,
            "known_source_denominator": denominator, "covered": covered,
            "conditional_completeness": matched_covered / matched_denominator if matched_denominator else None,
            "coverage_on_available_findings": covered / denominator if denominator else None,
            "overall_information_coverage": covered / denominator if denominator and not unknown else None,
            "scope": "eligible_localised_reference_findings_not_all_document_information"}


def resource_handoff(*, unique_sentences: int, source_atom_counts: list[int], assertion_atom_counts: list[list[int]]) -> dict:
    if len(source_atom_counts) != len(assertion_atom_counts):
        raise ValueError("One assertion-variant list per source finding required")
    values = [unique_sentences] + source_atom_counts + [x for rows in assertion_atom_counts for x in rows]
    if any(type(x) is not int or x < 0 for x in values):
        raise ValueError("Workload counts must be nonnegative integers")
    edges = sum(c * (c - 1) + 2 * c * sum(rs) for c, rs in zip(source_atom_counts, assertion_atom_counts))
    support = sum(sum(rs) for rs in assertion_atom_counts)
    return {"protocol": VERSION, "owner": "Stage4D_shared_accounting", "execution_enabled": False,
            "unique_sentence_requests": unique_sentences, "graph_pair_upper_bound_after_source_cache": edges,
            "support_pair_upper_bound": support, "neural_jobs_submitted": 0,
            "max_gpu_hours": None, "max_concurrent_jobs": 1, "automatic_retry": False,
            "required_before_execution": ["checkpoint_acquisition_permission", "licence_resolution",
                "pinned_atom_extractor_and_prompts", "token_inventory", "shared_budget_reservation",
                "bounded_execution_approval", "measured_smoke_throughput"],
            "gpu_hours_estimate": None, "reason": "No neural throughput measured; counts are not GPU hours"}


def nli_encoding(request: dict, tokenizer) -> dict:
    """Length-check the complete pair before any later neural execution."""
    ids = tokenizer.encode(request["premise"], request["hypothesis"], add_special_tokens=True, truncation=False)
    limit = request["protocol"]["max_length"]
    if len(ids) > limit:
        return {"status": "unassessable_context", "token_count": len(ids), "limit": limit, "input_ids": None}
    return {"status": "within_limit", "token_count": len(ids), "limit": limit, "input_ids": ids}


def finding_certainty_links(finding: dict, sentences: list[dict]) -> dict:
    """Link the original sentences, never average them into relation certainty."""
    if finding.get("status") not in {"single_sentence", "multi_sentence"}:
        return {"finding_id": finding.get("finding_id"), "status": "unavailable_localisation", "links": [], "value": None}
    links = []
    target_spans = {tuple(s) for s in finding["sentence_spans"]}
    for row in sentences:
        if row["source_version"] == finding["source_version"] and (row["char_start"], row["char_end"]) in target_spans:
            if str(row["document_id"]) != str(finding["document_id"]):
                continue
            links.append({"sentence_id": row["sentence_id"],
                          "cache_key": cache_key("sentence_certainty", {"text": row["text"]}, CERTAINTY_PROTOCOL)})
    if len(links) != len(target_spans):
        raise ValueError("Incomplete finding/sentence correspondence")
    return {"finding_id": finding["finding_id"], "status": finding["status"], "links": links,
            "value": None, "automatic_relation_certainty": False}


def support_pair_plan(document: dict, finding: dict, assertion_atoms: list[dict]) -> dict:
    """Use a complete source interval, preserving intervening context and offsets."""
    _unique_atoms(assertion_atoms)
    if not assertion_atoms:
        return {"status": "no_assertion_atoms", "requests": []}
    if finding.get("status") not in {"single_sentence", "multi_sentence"}:
        return {"status": "unavailable_localisation", "requests": []}
    if (str(document["document_id"]) != str(finding["document_id"])
            or stable_hash(document["text"]) != finding["document_text_hash"]):
        raise ValueError("Source document mismatch")
    spans = finding["spans"]
    if not spans or any(len(s) != 2 or any(type(i) is not int for i in s)
                        or not 0 <= s[0] < s[1] <= len(document["text"]) for s in spans):
        raise ValueError("Invalid source finding spans")
    start, end = min(s[0] for s in spans), max(s[1] for s in spans)
    requests = [dict(nli_request(document["text"][start:end], atom["text"]), atom_id=atom["atom_id"])
                for atom in assertion_atoms]
    return {"status": "prepared_not_executed", "finding_id": finding["finding_id"],
            "context_interval": [start, end], "requests": requests, "truncation": False}


def decomposition_request(text: str, *, query: str, source_identity: str, protocol: dict) -> dict:
    """Interchange for an existing atom extractor/reviser/relevance implementation.

    No automatic fallback to invented atoms, regex decomposition or a new model.
    Implementations must bind their complete prompts/checkpoint before execution.
    """
    if not text.strip() or not query.strip() or not source_identity:
        raise ValueError("Text, fixed relevance query and source provenance required")
    if not protocol.get("decomposer_model_revision") or not protocol.get("prompt_bundle_sha256"):
        return {"status": "blocked_unpinned_decomposer", "request": None}
    inputs = {"text": text, "query": query, "source_identity": source_identity}
    return {"status": "prepared_not_executed", "request": dict(inputs, protocol=protocol,
            cache_key=cache_key("atomic_decomposition", inputs, protocol))}


def adapt_prediction_ledger(rows: list[dict], *, field_paths: dict, status_values: dict) -> list[dict]:
    """Explicit Stage 4A field binding; no guessed names or status meanings.

    Paths are lists of literal dictionary keys. Preserve the original prediction
    identity so private evaluation rows join back to the full provenance ledger.
    """
    required = {"candidate_id", "condition_id", "source_version", "schema_hash", "status", "relations", "prediction_id"}
    if set(field_paths) != required or set(status_values.values()) - {"valid", "invalid", "missing", "failed"}:
        raise ValueError("Explicit canonical field and status mapping required")
    result = []
    for row in rows:
        mapped = {}
        for field, path in field_paths.items():
            if not isinstance(path, list) or not path or any(not isinstance(k, str) for k in path):
                raise ValueError("Field paths must be nonempty key lists")
            value = row
            for key in path:
                if not isinstance(value, dict) or key not in value:
                    raise ValueError("Declared prediction ledger field is absent")
                value = value[key]
            mapped[field] = value
        if mapped["status"] not in status_values:
            raise ValueError("Unmapped prediction status")
        mapped["status"] = status_values[mapped["status"]]
        if any(not isinstance(mapped[k], str) or not mapped[k] for k in required - {"relations"}):
            raise ValueError("Ledger identities/status must be nonempty strings")
        mapped["adapter_hash"] = stable_hash({"fields": field_paths, "statuses": status_values})
        result.append(mapped)
    return result
