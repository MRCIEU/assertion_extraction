"""Synthetic measurement rows only; no model loading or study result access."""
import copy
import importlib.util
import unittest

from schema_study.semantics.comparative_analysis import (
    paired_semantic_contrast, synthetic_glm_verification, validate_occurrences,
    weighted_semantic_estimates,
)


def row(index=0, **changes):
    value = {"corpus": "biored", "document_id": f"synthetic-doc-{index}",
             "occurrence_id": f"synthetic-finding-{index}", "group": "A",
             "condition_id": "formal-v2.A.E0.P0", "entity_level": "E0", "predicate_level": "P0",
             "inclusion_probability": 1.0, "stratum_id": "synthetic-stratum",
             "source_reference_hash": f"synthetic-source-{index}", "residual": False,
             "assertion_present": True, "source_denominator": 1, "retained_atoms": 1,
             "category_support": 1.0, "relation_support": 1.0,
             "source_status": "accepted", "evaluator_accepted": True,
             "measurement_identity": "synthetic-evaluator", "synthetic": True}
    value.update(changes)
    return value


def summary(rows):
    return weighted_semantic_estimates(rows)["results"][0]["all"]


class WeightedSemanticTests(unittest.TestCase):
    def test_unequal_probability_uses_weighted_ratio(self):
        result = summary([row(), row(1, inclusion_probability=.25, retained_atoms=0,
                                    category_support=0., relation_support=0.)])
        self.assertAlmostEqual(result["overall_retained_information_coverage"], .2)
        self.assertAlmostEqual(result["conditional_relation_support"], .2)
        self.assertEqual(result["HT_source_occurrence_total"], 5.)

    def test_absence_is_undefined_support_and_zero_known_coverage(self):
        result = summary([row(assertion_present=False, retained_atoms=None,
                              category_support=None, relation_support=None, evaluator_accepted=False)])
        self.assertIsNone(result["conditional_relation_support"])
        self.assertIsNone(result["conditional_completeness"])
        self.assertEqual(result["overall_retained_information_coverage"], 0.)

    def test_missing_execution_is_not_negative(self):
        result = summary([row(assertion_present=None, retained_atoms=None,
                              category_support=None, relation_support=None)])
        self.assertIsNone(result["overall_retained_information_coverage"])
        self.assertEqual(result["known_source_coverage_bounds"], [0., 1.])

    def test_unavailable_judgment_keeps_bounds(self):
        result = summary([row(), row(1, retained_atoms=None, relation_support=None, category_support=None)])
        self.assertIsNone(result["overall_retained_information_coverage"])
        self.assertEqual(result["known_source_coverage_bounds"], [.5, 1.])

    def test_unknown_denominator_cannot_be_filled_with_zero(self):
        result = summary([row(), row(1, source_denominator=None, retained_atoms=None,
                                    category_support=None, relation_support=None, source_status="unavailable")])
        self.assertIsNone(result["overall_retained_information_coverage"])
        self.assertEqual(result["HT_unknown_source_occurrences"], 1.)
        self.assertEqual(result["known_source_coverage_bounds"], [1., 1.])

    def test_source_denominator_and_weights_fixed_across_conditions(self):
        first = row()
        second = row(group="B", condition_id="formal-v2.B.E0.P0", source_denominator=2)
        with self.assertRaises(ValueError):
            validate_occurrences([first, second])

    def test_no_evaluator_acceptance_no_measured_score(self):
        with self.assertRaises(ValueError):
            summary([row(evaluator_accepted=False)])

    def test_residual_and_corpus_remain_separate(self):
        result = weighted_semantic_estimates([row(), row(1, residual=True), row(2, corpus="bc8")])
        self.assertEqual(len(result["results"]), 2)
        biored = next(x for x in result["results"] if x["corpus"] == "biored")
        self.assertEqual(biored["residual"]["occurrences"], 1)
        self.assertEqual(biored["non_residual"]["occurrences"], 1)


class PairedTests(unittest.TestCase):
    def sides(self):
        left = [row(i, document_id=f"synthetic-doc-{i // 2}") for i in range(6)]
        right = [dict(r, entity_level="E1", condition_id="formal-v2.A.E1.P0", retained_atoms=0) for r in left]
        return left, right

    def test_resamples_whole_documents_and_validated_edge(self):
        left, right = self.sides()
        hierarchy = {"schema_sha256": "synthetic-schema", "validated_by": "formal_analysis_v2.hierarchy_edges",
                     "entity_edges": [["E0", "E1"]], "predicate_edges": []}
        result = paired_semantic_contrast(left, right, replicates=25, hierarchy=hierarchy, axis="entity")
        self.assertEqual(result["matched_documents"], 3)
        self.assertEqual(result["estimate_second_minus_first"], -1.)
        self.assertEqual(result["ci95_percentile"], [-1., -1.])
        hierarchy["entity_edges"] = [["E1", "E2"]]
        with self.assertRaises(ValueError):
            paired_semantic_contrast(left, right, replicates=10, hierarchy=hierarchy, axis="entity")

    def test_partial_document_is_never_silently_intersected(self):
        left, right = self.sides()
        with self.assertRaises(ValueError):
            paired_semantic_contrast(left, right[:-1], replicates=10)
        result = paired_semantic_contrast(left, right[:-1], replicates=10,
                                          population_policy="common_complete_documents")
        self.assertEqual(result["matched_documents"], 2)
        self.assertEqual(result["excluded_documents"], [1, 1])

    def test_unknown_measurement_yields_no_fabricated_contrast(self):
        left, right = self.sides()
        right[0]["retained_atoms"] = None
        result = paired_semantic_contrast(left, right, replicates=10)
        self.assertIsNone(result["estimate_second_minus_first"])
        self.assertIsNone(result["ci95_percentile"])


class ActualSyntheticGLMTests(unittest.TestCase):
    @unittest.skipUnless(all(importlib.util.find_spec(x) for x in ("numpy", "pandas", "statsmodels")),
                         "Existing statistical packages required; no package installation")
    def test_actual_document_clustered_glm_fit(self):
        result = synthetic_glm_verification()
        self.assertTrue(result["converged"])
        self.assertTrue(result["synthetic"])
        self.assertEqual(result["conditions"], 72)
        self.assertEqual(result["documents"], 48)
        self.assertEqual(result["rows"], 3456)
        self.assertEqual(len(result["coefficients"]), len(result["cluster_robust_standard_errors"]))
        self.assertTrue(all(x > 0 for x in result["cluster_robust_standard_errors"]))
        self.assertFalse(result["certainty_clipped"])


if __name__ == "__main__":
    unittest.main()
