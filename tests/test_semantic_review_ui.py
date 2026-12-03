"""Synthetic source-review checks, without research text or model execution."""
import copy
import json
import stat
import tempfile
import unittest
from pathlib import Path

from schema_study.semantics.semantic_evaluation import parse_atomic_recall, stable_hash
from schema_study.semantics.semantic_review_ui import (build_review_bundle, render_review_html,
    validate_review_decisions, write_private_review, VERSION)
from schema_study.semantics.semantic_source_qc import QC_PROTOCOL, freeze_after_sampled_qc
from schema_study.datasets.source_identification import parse_pair_localisation
from test_semantic_operations import fixture


def review_fixture(pending=False):
    doc, candidate, request, raw, atomic_request, atom = fixture()
    localisation = parse_pair_localisation(doc, candidate, json.dumps(raw))
    parsed = parse_atomic_recall(atomic_request, json.dumps({"status": "complete", "atoms": [atom], "reason": "synthetic"}))
    sample = {"protocol": QC_PROTOCOL, "candidate_ids": [candidate["candidate_id"]],
              "source_frame_hash": stable_hash([[candidate["candidate_id"], stable_hash(doc["text"])]]),
              "synthetic": True}
    case = {"candidate_id": candidate["candidate_id"], "source_version": candidate["source_version"],
            "source_text": doc["text"], "entities": request["content"]["entities"],
            "localisation": None if pending else localisation,
            "decompositions": [] if pending else [parsed], "synthetic": True}
    kwargs = {} if pending else {"parsed_population": [parsed], "preselected_decomposition_keys": [parsed["decomposition_key"]]}
    return sample, [case], kwargs


def accepted_decisions(bundle):
    items = []
    for c in bundle["cases"]:
        items.append({"item_id": "localisation:" + c["candidate_id"], "source_hash": c["source_hash"],
                      "decision": "accept", "checks": dict.fromkeys(bundle["localisation_checks"], True), "reason": "synthetic", "qualifier_notes": "synthetic"})
        for d in c["decompositions"]:
            items.append({"item_id": "decomposition:" + d["decomposition_key"], "source_hash": c["source_hash"],
                          "decision": "accept", "checks": dict.fromkeys(bundle["decomposition_checks"], True), "reason": "synthetic", "qualifier_notes": "synthetic"})
    return {"version": VERSION, "bundle_hash": bundle["bundle_hash"], "sample_hash": bundle["sample_hash"],
            "source_frame_hash": bundle["source_frame_hash"], "source_only": True, "reviewer": "synthetic-reviewer",
            "human_review_completed": True, "systematic_failure": False, "items": items}


class SourceReviewTests(unittest.TestCase):
    def test_fixed_sample_and_no_performance_fields(self):
        sample, cases, kwargs = review_fixture()
        build_review_bundle(sample, cases, **kwargs)
        cases[0]["group"] = "A"
        with self.assertRaises(ValueError):
            build_review_bundle(sample, cases, **kwargs)
        del cases[0]["group"]
        sample["candidate_ids"] = ["another-synthetic-case"]
        with self.assertRaises(ValueError):
            build_review_bundle(sample, cases, **kwargs)

    def test_changed_quote_or_source_rejected(self):
        sample, cases, kwargs = review_fixture()
        cases[0]["entities"][0]["mentions"][0]["text"] = "invented synthetic quote"
        with self.assertRaises(ValueError):
            build_review_bundle(sample, cases, **kwargs)
        sample, cases, kwargs = review_fixture()
        cases[0]["localisation"]["source_hash"] = "changed"
        with self.assertRaises(ValueError):
            build_review_bundle(sample, cases, **kwargs)

    def test_pending_never_accepted(self):
        sample, cases, kwargs = review_fixture(pending=True)
        bundle = build_review_bundle(sample, cases, **kwargs)
        self.assertFalse(bundle["human_review_completed"])
        self.assertIn("pending", render_review_html(bundle))
        with self.assertRaises(ValueError):
            validate_review_decisions(bundle, accepted_decisions(bundle))

    def test_receipt_integrates_without_protocol_change(self):
        sample, cases, kwargs = review_fixture()
        bundle = build_review_bundle(sample, cases, **kwargs)
        receipt = validate_review_decisions(bundle, accepted_decisions(bundle))
        frozen = freeze_after_sampled_qc(kwargs["parsed_population"], receipt=receipt)
        self.assertEqual(frozen[0]["status"], "frozen")
        self.assertTrue(frozen[0]["review"]["individually_human_reviewed"])
        self.assertFalse(bundle["human_review_completed"])

    def test_missing_checks_or_review_decisions_fail(self):
        sample, cases, kwargs = review_fixture()
        bundle = build_review_bundle(sample, cases, **kwargs)
        for mutation in (lambda d: d.update(systematic_failure=True),
                         lambda d: d.update(reviewer=" "),
                         lambda d: d.update(human_review_completed=False),
                         lambda d: d["items"].pop(),
                         lambda d: d["items"][0]["checks"].update(source_offsets=False)):
            decisions = accepted_decisions(bundle)
            mutation(decisions)
            with self.assertRaises(ValueError):
                validate_review_decisions(bundle, decisions)

    def test_bundle_and_sample_rebinding_rejected(self):
        sample, cases, kwargs = review_fixture()
        bundle = build_review_bundle(sample, cases, **kwargs)
        decisions = accepted_decisions(bundle)
        decisions["sample_hash"] = "other-sample"
        with self.assertRaises(ValueError):
            validate_review_decisions(bundle, decisions)
        bundle["cases"][0]["source_text"] += " modified"
        with self.assertRaises(ValueError):
            render_review_html(bundle)

    def test_script_escape_and_unicode_rendering(self):
        sample, cases, kwargs = review_fixture(pending=True)
        cases[0]["source_text"] += ' 😀 </script><script>alert("synthetic")</script>'
        bundle = build_review_bundle(sample, cases, **kwargs)
        document = render_review_html(bundle)
        self.assertNotIn('<script>alert("synthetic")</script>', document)
        self.assertIn(r"\u003c/script\u003e", document)
        self.assertIn("Array.from(s).slice(a,b)", document)
        self.assertIn("connect-src 'none'", document)
        self.assertNotIn("innerHTML", document)
        self.assertNotIn("fetch(", document)

    def test_private_exclusive_output(self):
        sample, cases, kwargs = review_fixture(pending=True)
        bundle = build_review_bundle(sample, cases, **kwargs)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.PRIVATE.html"
            write_private_review(bundle, path)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            with self.assertRaises(FileExistsError):
                write_private_review(bundle, path)


if __name__ == "__main__":
    unittest.main()
