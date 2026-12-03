"""Synthetic contract/aggregation tests only: no evaluator validity claims."""
from __future__ import annotations
import copy
import tempfile
import unittest
from pathlib import Path
from schema_study.semantics.semantic_evaluation import (
    ATOM_PROTOCOL, CERTAINTY_PROTOCOL, NLI_PROTOCOL, MeasurementCache, stable_hash, cache_key,
    certainty_requests, certainty_encoding, certainty_result, nli_request, nli_result,
    nli_encoding, atomic_pair_plan, graph_completeness, assertion_support,
    validate_atomic_source, evaluation_population, coverage_summary, resource_handoff,
    finding_certainty_links, support_pair_plan, decomposition_request, adapt_prediction_ledger,
)
from schema_study.datasets.source_identification import prepare_source_inventory, accept_localised_finding
from schema_study.semantics.verbalisation import verbalise_schema_assertion, verbalise
from schema_study.semantics.semantic_measures import measurement_identifier


def fixture():
    title = "Synthetic experiment"
    abstract = "Compound X may bind protein Y. Protein Y was measured. Compound X did not increase it."
    text = title + " " + abstract
    doc = {"document_id": "synthetic-doc", "text": text, "title_char_end": len(title),
           "abstract_char_start": len(title) + 1, "separator": " ", "split": "train"}
    mentions = []
    for label in ("Compound X", "protein Y", "Protein Y"):
        start = 0
        while True:
            start = text.find(label, start)
            if start < 0:
                break
            mentions.append({"document_id": doc["document_id"], "mention_id": f"synthetic-{start}",
                             "text": label, "char_start": start, "char_end": start + len(label)})
            start += len(label)
    candidate = {"candidate_id": "synthetic-pair", "document_id": doc["document_id"],
                 "mention_ids_1": [x["mention_id"] for x in mentions if x["text"] == "Compound X"],
                 "mention_ids_2": [x["mention_id"] for x in mentions if x["text"].lower() == "protein y"]}
    return doc, mentions, candidate


def inventory():
    d, m, c = fixture()
    return prepare_source_inventory(d, m, [c], corpus="biored", source_version="synthetic-release")


def located(two=False):
    doc, _, _ = fixture()
    inv = inventory()
    sentence = inv["sentences"][1]
    spans = [{"start": sentence["char_start"], "end": sentence["char_end"], "quotation": sentence["text"]}]
    if two:
        last = inv["sentences"][-1]
        spans.append({"start": last["char_start"], "end": last["char_end"], "quotation": last["text"]})
    return accept_localised_finding(doc, inv["candidates"][0], {"status": "located", "spans": spans}, method_revision="synthetic-review-v1")


def atoms(prefix, texts):
    return [{"atom_id": f"{prefix}{i}", "text": t} for i, t in enumerate(texts)]


def judgments(c, r, entailing=(), contradicting=()):
    return [{"premise_atom_id": p["premise_atom_id"], "hypothesis_atom_id": p["hypothesis_atom_id"],
             "label": "entailment" if (p["premise_atom_id"], p["hypothesis_atom_id"]) in entailing else
             "contradiction" if (p["premise_atom_id"], p["hypothesis_atom_id"]) in contradicting else "neutral"}
            for p in atomic_pair_plan(c, r)]


def schema():
    return {"status": "accepted", "schema_version": "synthetic-v1", "entity_categories": {
        "chemical": {"name": "chemical entity", "definition": "Synthetic chemical category.", "definition_source": "synthetic", "kind": "biomedical", "evidence_basis": "external_resource"},
        "protein": {"name": "protein", "definition": "Synthetic protein category.", "definition_source": "synthetic", "kind": "biomedical"},
        "generic": {"name": "entity", "definition": "Generic entity.", "definition_source": "synthetic", "kind": "generic"},
        "other": {"name": "other or unresolved entity", "definition": "Operational fallback.", "definition_source": "synthetic", "kind": "operational_residual"},
    }, "predicates": {
        "associated": {"status": "accepted", "definition": "Association without a causal claim.", "definition_source": "synthetic", "template": "{a} is associated with {b}."},
        "binding": {"status": "accepted", "definition": "Binding without direction.", "definition_source": "synthetic", "template": "{a} and {b} bind one another."},
    }}


def output(relations=None):
    return {"entity_a_type": "chemical", "entity_b_type": "protein", "relations": ["associated"] if relations is None else relations}


class SourceInventoryTests(unittest.TestCase):
    def test_exact_offsets_and_all_mentions(self):
        inv = inventory(); doc, mentions, _ = fixture()
        self.assertEqual(len(inv["mentions"]), len(mentions))
        for s in inv["sentences"]:
            self.assertEqual(doc["text"][s["char_start"]:s["char_end"]], s["text"])
        self.assertTrue(all(m["sentence_ids"] for m in inv["mentions"]))

    def test_corpus_and_source_namespace(self):
        d, m, c = fixture()
        a = inventory()["sentences"][0]["sentence_id"]
        b = prepare_source_inventory(d, m, [c], corpus="bc8", source_version="synthetic-release")["sentences"][0]["sentence_id"]
        self.assertNotEqual(a, b)

    def test_deterministic_and_prediction_blind(self):
        d, m, c = fixture(); first = inventory()
        c["gold_labels"] = ["binding"]
        self.assertEqual(first, prepare_source_inventory(d, m, [c], corpus="biored", source_version="synthetic-release"))

    def test_cooccurrence_never_asserts_support(self):
        row = inventory()["candidates"][0]
        self.assertFalse(row["cooccurrence_is_support"])
        self.assertEqual(row["finding_status"], "not_localised")
        self.assertTrue(any(p["kind"] == "multi_sentence" for p in row["potential_passages"]))
        self.assertEqual(row["full_document_span"], [0, len(fixture()[0]["text"])])

    def test_missing_mention_retained(self):
        d, m, c = fixture(); c["mention_ids_2"] = ["synthetic-missing"]
        row = prepare_source_inventory(d, m, [c], corpus="biored", source_version="s")["candidates"][0]
        self.assertEqual(row["retrieval_status"], "unavailable_mentions")
        self.assertEqual(row["finding_status"], "not_localised")

    def test_composite_same_span_links_kept(self):
        d, m, c = fixture(); extra = dict(m[0], mention_id="synthetic-second-concept")
        inv = prepare_source_inventory(d, m+[extra], [c], corpus="biored", source_version="s")
        self.assertEqual(inv["mentions"][0]["sentence_ids"], inv["mentions"][-1]["sentence_ids"])

    def test_bad_offset_rejected(self):
        d, m, c = fixture(); m[0]["char_start"] += 1
        with self.assertRaises(ValueError):
            prepare_source_inventory(d, m, [c], corpus="biored", source_version="s")

    def test_localisation_single_and_discontinuous_multi(self):
        self.assertEqual(located()["status"], "single_sentence")
        self.assertEqual(located(True)["status"], "multi_sentence")
        self.assertFalse(located()["semantic_support_verified"])

    def test_quotation_requires_exact_span(self):
        d, _, _ = fixture(); c = inventory()["candidates"][0]
        with self.assertRaises(ValueError):
            accept_localised_finding(d, c, {"status": "located", "spans": [{"start": 0, "end": 4, "quotation": "not source"}]}, method_revision="v1")

    def test_ambiguous_and_unavailable_distinct(self):
        d, _, _ = fixture(); c = inventory()["candidates"][0]
        for status in ("ambiguous", "unavailable", "not_found"):
            self.assertEqual(accept_localised_finding(d, c, {"status": status}, method_revision="v1")["status"], status)


class CertaintyTests(unittest.TestCase):
    def test_dedup_has_occurrence_links(self):
        s = inventory()["sentences"][0]
        result = certainty_requests([s, dict(s, sentence_id="synthetic-second-occurrence", document_id="synthetic-other")])
        self.assertEqual(len(result["requests"]), 1)
        self.assertEqual(len(result["occurrences"]), 2)

    def test_unbounded_raw_regression_not_probability(self):
        req = certainty_requests(inventory()["sentences"])["requests"][0]
        result = certainty_result(req, 6.1, full_token_count=70)
        self.assertEqual(result["value"], 6.1)
        self.assertTrue(result["outside_annotation_range"])
        self.assertTrue(result["truncated"])
        self.assertFalse(result["clipped"])
        self.assertIsNone(result["finding_certainty"])

    def test_official_padding_and_truncation_contract(self):
        class Tokenizer:
            pad_token_id = 0
            def encode(self, text, **kw):
                return list(range(60 if kw.get("truncation") else 70))
        enc = certainty_encoding("synthetic", Tokenizer())
        self.assertEqual(len(enc["input_ids"]), 60)
        self.assertTrue(enc["truncated"])
        self.assertFalse(enc["attention_mask_supplied"])

    def test_nonfinite_output_rejected(self):
        req = certainty_requests(inventory()["sentences"])["requests"][0]
        with self.assertRaises(ValueError):
            certainty_result(req, float("nan"), full_token_count=5)

    def test_finding_link_never_averages(self):
        result = finding_certainty_links(located(True), inventory()["sentences"])
        self.assertEqual(len(result["links"]), 2)
        self.assertIsNone(result["value"])
        self.assertFalse(result["automatic_relation_certainty"])


class NliAndGraphTests(unittest.TestCase):
    def test_direction_changes_identity(self):
        self.assertNotEqual(nli_request("X", "Y")["cache_key"], nli_request("Y", "X")["cache_key"])

    def test_neutral_and_contradiction_retained(self):
        self.assertEqual(nli_result({"entailment": .1, "neutral": .7, "contradiction": .2})["label"], "neutral")
        self.assertEqual(nli_result({"entailment": .1, "neutral": .2, "contradiction": .7})["label"], "contradiction")

    def test_tie_unassessable(self):
        self.assertIsNone(nli_result({"entailment": .5, "neutral": .5, "contradiction": 0})["label"])

    def test_invalid_distribution(self):
        with self.assertRaises(ValueError):
            nli_result({"entailment": .5, "neutral": .5, "contradiction": .1})

    def test_context_overflow_not_truncated(self):
        class Tokenizer:
            def encode(self, *args, **kwargs):
                assert kwargs["truncation"] is False
                return list(range(513))
        result = nli_encoding(nli_request("X", "Y"), Tokenizer())
        self.assertEqual(result["status"], "unassessable_context")
        self.assertIsNone(result["input_ids"])

    def test_complete_interval_keeps_intervening_sentence(self):
        d, _, _ = fixture()
        result = support_pair_plan(d, located(True), atoms("r", ["Synthetic assertion."]))
        self.assertIn("was measured", result["requests"][0]["premise"])
        self.assertFalse(result["truncation"])

    def test_stale_source_rejected(self):
        d, _, _ = fixture(); d["text"] += " Changed."
        with self.assertRaises(ValueError):
            support_pair_plan(d, located(), atoms("r", ["Synthetic assertion."]))

    def test_no_assertion_has_no_support(self):
        result = assertion_support([], assertion_exists=False)
        self.assertIsNone(result["score"])
        self.assertEqual(result["status"], "no_assertion")

    def test_unknown_atom_retains_denominator(self):
        result = assertion_support([{"atom_id": "a", "label": "entailment"}, {"atom_id": "b", "label": None}], assertion_exists=True)
        self.assertEqual(result["denominator"], 2)
        self.assertIsNone(result["score"])
        self.assertEqual(result["bounds"], [.5, 1.])

    def test_pair_count_no_response_response(self):
        c, r = atoms("c", ["A", "B", "C"]), atoms("r", ["D", "E"])
        self.assertEqual(len(atomic_pair_plan(c, r)), 18)
        self.assertFalse(any(p["premise_atom_id"].startswith("r") and p["hypothesis_atom_id"].startswith("r") for p in atomic_pair_plan(c, r)))

    def test_graph_duplicate_source_fact_scc(self):
        c, r = atoms("c", ["X binds Y.", "Y binds X."]), atoms("r", ["X binds Y."])
        result = graph_completeness(c, r, judgments(c, r, {("c0","c1"),("c1","c0"),("r0","c0")}))
        self.assertEqual(result["denominator"], 1)
        self.assertEqual(result["score"], 1)

    def test_graph_partial_and_uncovered_basis(self):
        c, r = atoms("c", ["X binds Y.", "Dose is 5 mg.", "A dose was specified."]), atoms("r", ["X binds Y."])
        result = graph_completeness(c, r, judgments(c, r, {("r0","c0"),("c1","c2")}))
        self.assertAlmostEqual(result["score"], 1/3)
        self.assertEqual([x["representative"] for x in result["uncovered_basis"]], ["c1"])

    def test_hedge_and_negation_synthetic_labels_not_model_test(self):
        c = atoms("c", ["X may bind Y."]); r = atoms("r", ["X definitely binds Y."])
        labels = judgments(c, r, {("r0","c0")})
        self.assertEqual(graph_completeness(c, r, labels)["score"], 1)
        support = assertion_support([{"atom_id": "r0", "label": "neutral"}], assertion_exists=True)
        self.assertEqual(support["score"], 0)
        negation = assertion_support([{"atom_id": "r0", "label": "contradiction"}], assertion_exists=True)
        self.assertEqual(negation["counts"], {"contradiction": 1})

    def test_missing_edge_not_neutral(self):
        c, r = atoms("c", ["A"]), atoms("r", ["B"])
        result = graph_completeness(c, r, judgments(c, r)[:-1])
        self.assertEqual(result["status"], "incomplete_judgments")
        self.assertIsNone(result["score"])

    def test_empty_response_completeness_zero_not_support(self):
        c = atoms("c", ["A"])
        self.assertEqual(graph_completeness(c, [], [])["score"], 0)
        self.assertIsNone(assertion_support([], assertion_exists=False)["score"])

    def test_duplicate_edges_rejected(self):
        c, r = atoms("c", ["A"]), atoms("r", ["B"]); j = judgments(c, r)
        with self.assertRaises(ValueError):
            graph_completeness(c, r, j + j[:1])

    def test_no_source_is_undefined(self):
        self.assertIsNone(graph_completeness([], atoms("r", ["B"]), [])["score"])

    def test_atom_decomposition_fails_closed_unpinned(self):
        self.assertEqual(decomposition_request("text", query="pair", source_identity="s", protocol=ATOM_PROTOCOL)["status"], "blocked_unpinned_decomposer")

    def test_relevance_and_source_span_contract(self):
        p = dict(ATOM_PROTOCOL, decomposer_model_revision="synthetic", prompt_bundle_sha256="synthetic")
        a = {"atom_id":"a", "text":"Synthetic proposition", "relevance_score":3.5, "source_spans":[[0,4]], "revision_status":"self_contained", "decomposition_id":"synthetic"}
        self.assertEqual(len(validate_atomic_source("text", [a], query="pair", protocol=p)), 1)
        self.assertEqual(validate_atomic_source("text", [dict(a,relevance_score=3)], query="pair", protocol=p), [])


class VerbalisationTests(unittest.TestCase):
    def test_association_not_causation_and_external_type_separate(self):
        result = verbalise_schema_assertion("Synthetic X", "Synthetic Y", output(), schema())
        self.assertNotIn("cause", result["text"])
        self.assertEqual(result["category_statements"][0]["evidence_basis"], "external_resource")
        self.assertFalse(result["source_evidence_augmented"])

    def test_relation_order_does_not_change_rendering_identity(self):
        a = verbalise_schema_assertion("X", "Y", output(["associated", "binding"]), schema())
        b = verbalise_schema_assertion("X", "Y", output(["binding", "associated"]), schema())
        self.assertEqual(a["assertion_hash"], b["assertion_hash"])

    def test_unknown_predicate_no_fallback(self):
        with self.assertRaises(ValueError):
            verbalise_schema_assertion("X", "Y", output(["unknown"]), schema())

    def test_e0_generic_does_not_add_biological_claims(self):
        o = dict(output(), entity_a_type="generic", entity_b_type="generic")
        self.assertEqual(verbalise_schema_assertion("X", "Y", o, schema())["text"], '"X" is associated with "Y".')

    def test_residual_retained_but_not_biological_nli_atom(self):
        o = dict(output(), entity_a_type="other")
        result = verbalise_schema_assertion("X", "Y", o, schema())
        self.assertNotIn("operational", result["text"])
        self.assertIn("operational", result["category_statements"][0]["text"])

    def test_empty_relations_no_assertion(self):
        result = verbalise_schema_assertion("X", "Y", output([]), schema())
        self.assertIsNone(result["text"])

    def test_template_attribute_lookup_rejected(self):
        s = schema(); s["predicates"]["associated"]["template"] = "{a.__class__} {b}"
        with self.assertRaises(ValueError):
            verbalise_schema_assertion("X", "Y", output(), s)

    def test_unaccepted_schema_rejected(self):
        s = schema(); s["status"] = "draft"
        with self.assertRaises(ValueError):
            verbalise_schema_assertion("X", "Y", output(), s)

    def test_historical_renderer_unchanged(self):
        self.assertEqual(verbalise("NO_RELATION", "X", "Y")["status"], "no_positive_assertion")


class PopulationAndCacheTests(unittest.TestCase):
    def expected(self):
        return [{"candidate_id": x, "condition_id":"E0P0", "source_version":"synthetic-s", "schema_hash":"synthetic-h"} for x in ("a","b","c")]

    def test_missing_and_unannotated_positive_retained(self):
        expected = self.expected()
        pred = [dict(expected[1], status="valid", prediction_id="synthetic-p", relations=["associated"])]
        refs = [{"finding_id":"synthetic-f", "candidate_id":"a", "source_version":"synthetic-s"}]
        result = evaluation_population(refs, pred, expected)
        self.assertEqual(result["n_expected"], 3)
        self.assertEqual(result["rows"][0]["prediction_status"], "missing")
        self.assertEqual(result["rows"][1]["comparison_status"], "prediction_without_reference_annotation")

    def test_explicit_nested_ledger_binding(self):
        expected = self.expected()[0]
        upstream = {"payload": dict(expected, status="accepted", prediction_id="synthetic-p", relations=["associated"])}
        fields = {k:["payload",k] for k in upstream["payload"]}
        result = adapt_prediction_ledger([upstream], field_paths=fields, status_values={"accepted":"valid"})
        self.assertEqual(result[0]["status"], "valid")
        self.assertEqual(evaluation_population([], result, [expected])["n_predicted_positive"], 1)
        with self.assertRaises(ValueError):
            adapt_prediction_ledger([upstream], field_paths=fields, status_values={"different":"valid"})

    def test_duplicate_retry_not_silently_selected(self):
        expected = self.expected(); p = dict(expected[0], status="valid", prediction_id="p", relations=[])
        with self.assertRaises(ValueError):
            evaluation_population([], [p,p], expected)

    def test_population_source_mismatch(self):
        expected = self.expected(); p = dict(expected[0], status="valid", prediction_id="p", relations=[], source_version="changed")
        with self.assertRaises(ValueError):
            evaluation_population([], [p], expected)

    def test_conditional_vs_overall_coverage(self):
        rows = [{"finding_id":"a", "denominator":2, "covered":2, "assertion_exists":True},
                {"finding_id":"b", "denominator":2, "covered":0, "assertion_exists":False}]
        result = coverage_summary(rows)
        self.assertEqual(result["conditional_completeness"], 1)
        self.assertEqual(result["overall_information_coverage"], .5)
        rows.append({"finding_id":"c", "denominator":None, "covered":None, "assertion_exists":True})
        self.assertIsNone(coverage_summary(rows)["overall_information_coverage"])

    def test_cache_revision_invalidation_and_conflict(self):
        a = cache_key("nli", {"p":"a"}, {"revision":"1"})
        b = cache_key("nli", {"p":"a"}, {"revision":"2"})
        self.assertNotEqual(a,b)
        with tempfile.TemporaryDirectory() as tmp:
            cache = MeasurementCache(Path(tmp)/"synthetic.sqlite")
            cache.put(a, {"label":"neutral"}); cache.put(a, {"label":"neutral"})
            with self.assertRaises(ValueError):
                cache.put(a, {"label":"entailment"})
            self.assertEqual(cache.get(a), {"label":"neutral"}); cache.close()

    def test_resource_handoff_not_execution_permission(self):
        r = resource_handoff(unique_sentences=10, source_atom_counts=[3], assertion_atom_counts=[[2,2]])
        self.assertEqual(r["graph_pair_upper_bound_after_source_cache"], 30)
        self.assertEqual(r["support_pair_upper_bound"], 4)
        self.assertFalse(r["execution_enabled"])
        self.assertIsNone(r["gpu_hours_estimate"])

    def test_legacy_measurement_hash_compatible(self):
        import hashlib, json
        fields = ("source_version","finding_id","evaluation_text","assertion","predicate_interpretation","verbalisation","direction","method","model_revision","prompt_version","calibration_version")
        row = {x:"synthetic" for x in fields}
        old = hashlib.sha256(json.dumps(row,ensure_ascii=False,sort_keys=True,default=str).encode()).hexdigest()
        self.assertEqual(measurement_identifier(row), old)


if __name__ == "__main__":
    unittest.main()
