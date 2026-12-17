"""Structural repair never authorises an observation for scientific analysis."""
from copy import deepcopy
import json
import unittest

from schema_study.semantics.deterministic_source import process, request
from schema_study.semantics.semantic_evaluation import stable_hash
from schema_study.source_grounded.correspondence import inspect_atoms
from schema_study.source_grounded.receipts import audit_one


class Correspondence(unittest.TestCase):
    def setUp(self):
        from test_deterministic_source import DeterministicSource
        f = DeterministicSource()
        f.setUp()
        self.q, self.v, self.a = f.q, f.v, f.atom
        self.refs = self.a["entity_references"]
        for ref in self.refs:
            ref["occurrences"] = 1

    def result(self):
        return inspect_atoms(self.q, json.dumps(self.v), complete=True)

    def atom(self):
        return self.result()["findings"][0]["atoms"][0]

    def rebind(self, text, anchors):
        original = self.q["original_request"]
        content = original["content"]
        content["source"] = text
        content["sentences"] = [dict(start=0, end=len(text), quotation=text, sentence_id=0)]
        for entity, positions in zip(content["entities"], anchors):
            entity["mentions"] = [dict(start=i, end=i+1, text=text[i]) for i in positions]
        original["source_hash"] = stable_hash(text)
        original["messages"][1]["content"] = json.dumps(content, sort_keys=True, ensure_ascii=False)
        original["prompt_hash"] = stable_hash(original["messages"])
        self.q = request(original)

    def test_exact_singleton_replay_without_mutation(self):
        before = deepcopy(self.v)
        item = self.atom()
        self.assertEqual(item["review_mask"], "<ENTITY_A> may not affect <ENTITY_B>.")
        self.assertTrue(item["strict_isolated"])
        self.assertFalse(item["scientific_acceptance"])
        self.assertEqual(item["original"], before["findings"][0]["atoms"][0])
        self.assertEqual(before, self.v)
        self.assertFalse(self.result()["final_eligible"])
        self.assertIsNone(self.result()["denominator"])
        with self.assertRaises(ValueError):
            process(self.q, json.dumps(self.v))

    def test_receipt_keeps_raw_and_failure(self):
        from test_receipts import Receipts
        f = Receipts()
        f.setUp()
        raw = json.dumps(self.v)
        v = audit_one(f.q, dict(f.output,raw=raw), f.clock, {})
        self.assertEqual(v["raw"], raw)
        self.assertEqual(v["status"], "invalid_structure_or_scope")
        self.assertFalse(v["structurally_complete"])
        self.assertFalse(v["eligible_for_final_measurement"])
        self.assertTrue(v["correspondence_audit"]["findings"][0]["atoms"][0]["strict_isolated"])

    def test_failures_do_not_remove_siblings(self):
        items = self.v["findings"][0]["atoms"]
        items.insert(0, dict(self.a, sentence_ids=[1], component="entity"))
        atoms = self.result()["findings"][0]["atoms"]
        self.assertEqual(len(atoms), 2)
        self.assertIn("unknown_component", atoms[0]["issues"])
        self.assertIsNone(atoms[0]["review_mask"])
        self.assertTrue(atoms[1]["strict_isolated"])

    def test_incorrect_count_never_repaired(self):
        for n in (0, -1, False, True, 1.0, 2, "1", None, [], {}):
            self.refs[0]["occurrences"] = n
            self.assertIsNone(self.atom()["review_mask"])

    def test_multi_match_cannot_infer_all(self):
        self.a["text"] = "A and A affect B"
        self.rebind(self.a["text"], [[0, 6], [15]])
        self.refs[0]["occurrences"] = 2
        self.assertFalse(self.atom()["strict_isolated"])
        self.refs[0]["occurrences"] = "all"
        self.assertTrue(self.atom()["strict_isolated"])

    def test_wrong_alias_mapping(self):
        self.a["entity_aliases"] = {"A":"B","B":"A"}
        self.assertIn("invalid_alias_container_or_name",self.atom()["issues"])
        self.assertIsNone(self.atom()["review_mask"])

    def test_ambiguous_quote(self):
        text = self.a["text"] + " " + self.a["text"]
        self.rebind(text, [[0,20],[17,37]])
        self.assertIn("ambiguous_quote", self.atom()["issues"])

    def test_residual_mention(self):
        self.a["text"] = "A and A affect B"
        self.rebind(self.a["text"], [[0], [15]])
        self.assertIn("unverified_residual_name", self.atom()["issues"])
        self.assertIsNone(self.atom()["source_only_mask"])

    def test_missing_target_no_partial_mask(self):
        self.a["text"] = "A may not affect"
        item = self.atom()
        self.assertIn("missing_surface",item["issues"])
        self.assertIsNone(item["review_mask"])
        self.assertEqual(item["source_roles"], ["A"])

    def test_overlapping_source_mentions(self):
        self.rebind(self.a["text"], [[0],[0,17]])
        self.assertIn("overlapping_source_mentions",self.atom()["issues"])
        self.assertIsNone(self.atom()["source_only_mask"])

    def test_changed_source(self):
        self.q["content"]["source"] = "Altered"
        with self.assertRaises(ValueError):
            self.result()

    def test_malformed_and_truncated(self):
        for raw in ('{"findings":[],"findings":[]}', "null", "{", '{"complete":NaN}'):
            self.assertEqual(inspect_atoms(self.q,raw,complete=True)["issues"],["invalid_json"])
        self.assertEqual(inspect_atoms(self.q,json.dumps(self.v),complete=False)["findings"],[])

    def test_duplicate_atoms_are_retained_not_counted_twice(self):
        self.v["findings"][0]["atoms"].append(deepcopy(self.a))
        atoms = self.result()["findings"][0]["atoms"]
        self.assertEqual(len({x["key"] for x in atoms}),2)
        self.assertTrue(all("duplicate_atom" in x["issues"] and not x["strict_isolated"] for x in atoms))

    def test_malformed_reference_cannot_create_alias(self):
        for invalid in (None, True, "A", {"alias":1}, {"alias":[],"text":"A","occurrences":1}):
            self.refs[0] = invalid
            self.assertIsNone(self.atom()["review_mask"])

    def test_full_response_not_rewritten(self):
        self.a["component"] = "entity"
        self.assertIn("unknown_component",self.atom()["issues"])
        self.assertIsNone(self.atom()["review_mask"])
        self.assertEqual(self.atom()["original"]["component"],"entity")

    def test_source_pair_check_separate_from_atom(self):
        item = self.result()["findings"][0]
        self.assertEqual(item["annotated_roles"], ["A", "B"])
        self.assertIsNone(item["masked_finding_issue"])
        self.assertEqual(item["masked_finding"], "<ENTITY_A> may not affect <ENTITY_B>.")

    def test_document_mentions_never_expand_finding(self):
        original = self.q["original_request"]
        src = original["content"]
        src["sentences"] = [dict(start=0, end=1, quotation="A", sentence_id=0),
                            dict(start=2, end=19, quotation="may not affect B.", sentence_id=1)]
        original["messages"][1]["content"] = json.dumps(src, sort_keys=True, ensure_ascii=False)
        original["prompt_hash"] = stable_hash(original["messages"])
        self.q = request(original)
        self.a["sentence_ids"] = [1]
        self.a["text"] = "may not affect B."
        result = self.result()["findings"][0]
        self.assertEqual(result["annotated_roles"], ["A"])
        self.assertIsNone(result["masked_finding"])
        self.assertEqual(result["masked_finding_issue"], "both_target_spans_required")
        self.assertEqual(result["evidence"]["quotations"], ["A"])
        self.assertFalse(result["atoms"][0]["in_scope"])
        self.assertIsNone(result["atoms"][0]["source_only_mask"])
        self.assertIsNone(result["atoms"][0]["review_mask"])
        self.v["findings"][0]["sentence_ids"] = [0,1]
        self.assertIsNotNone(self.result()["findings"][0]["masked_finding"])

    def test_false_component_not_relabelled(self):
        self.a["component"] = "entity"
        item = self.result()["findings"][0]
        self.assertIsNotNone(item["masked_finding"])
        self.assertFalse(item["atoms"][0]["strict_isolated"])
        self.assertFalse(item["atoms"][0]["scientific_acceptance"])
