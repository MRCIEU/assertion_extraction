"""Synthetic whole-document bootstrap, interaction, and report integrity checks."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from schema_study.analysis.condition_comparisons import generate_report, granularity_interaction, paired_difference, semantic_specificity, analyse_common_effects
from test_formal_evaluation_v2 import evaluate, gold, perfect, schema


class AnalysisTests(unittest.TestCase):
    def test_paired_bootstrap_identical(self):
        first=evaluate(perfect())
        second=copy.deepcopy(first)
        value=paired_difference(first,second,replicates=30)
        self.assertEqual(value["estimate"],0)
        self.assertEqual(value["ci95_percentile"],[0,0])
        self.assertEqual(value["matched_documents"],3)
        self.assertFalse(value["training_seed_uncertainty_estimated"])

    def test_paired_gain_and_determinism(self):
        first=evaluate([])
        second=evaluate(perfect())
        a=paired_difference(first,second,replicates=80,seed=99)
        b=paired_difference(first,second,replicates=80,seed=99)
        self.assertEqual(a,b)
        self.assertEqual(a["estimate"],1)
        self.assertEqual(a["resampling_unit"],"document")

    def test_interaction_manual(self):
        low=evaluate([])
        high=evaluate(perfect())
        value=granularity_interaction(low,low,low,high,replicates=20)
        self.assertEqual(value["estimate"],1)

    def test_different_population_requires_explicit_policy(self):
        first=evaluate(perfect())
        second=evaluate(perfect(gold()[:2]),rows=gold()[:2])
        with self.assertRaises(ValueError):paired_difference(first,second,replicates=20)
        value=paired_difference(first,second,replicates=20,population_policy="common_complete_documents")
        self.assertEqual(value["excluded_documents_per_condition"],[1,0])
        self.assertEqual(value["matched_candidates"],2)

    def test_different_space_and_corpus_rejected(self):
        first=evaluate(perfect())
        second=evaluate(perfect(),common_level=("ROOT","RELATED"))
        with self.assertRaises(ValueError):paired_difference(first,second,replicates=20)
        second=copy.deepcopy(first);second["dataset"]="bc8"
        with self.assertRaises(ValueError):paired_difference(first,second,replicates=20)

    def test_structural_specificity_non_numeric_levels(self):
        rows=semantic_specificity(schema())
        related=next(r for r in rows if r["axis"]=="predicate" and r["level"]=="RELATED")
        positive=next(r for r in rows if r["axis"]=="predicate" and r["label"]=="Positive")
        self.assertEqual(related["structural_specificity_bits"],0)
        self.assertEqual(positive["structural_specificity_bits"],1)

    def test_analysis_no_results_does_not_invent(self):
        self.assertEqual(analyse_common_effects([],schema(),replicates=20),[])

    def test_empty_formal_report_has_complete_structure(self):
        matrix=[{"group":g,"condition_id":g+"-condition"} for g in "ABC"]
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/"formal_report"
            result=generate_report(matrix,[],schema(),path,bootstrap_replicates=20)
            self.assertEqual(result["expected_evaluation_cells"],6)
            self.assertEqual(result["validated_evaluation_cells"],0)
            self.assertFalse(result["interim_scientific_report_complete"])
            self.assertEqual(len(result["sections"]),10)
            self.assertEqual(len(list(path.glob("*.svg"))),10)
            rows=json.loads((path/"10_completeness_validity.json").read_text())
            self.assertTrue(all(r["valid_fraction"] is None for r in rows))

    def test_synthetic_never_formal(self):
        matrix=[{"group":g,"condition_id":g+"-condition"} for g in "ABC"]
        records=[]
        for group in "ABC":
            for dataset,split in [("biored","test"),("bc8","bc8")]:
                value=evaluate(perfect(),group=group)
                value.update(condition_id=group+"-condition",dataset=dataset,split=split,accepted=True,synthetic=True)
                records.append(value)
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/"synthetic_report"
            result=generate_report(matrix,records,schema(),path,synthetic=True,bootstrap_replicates=20)
            self.assertEqual(result["validated_evaluation_cells"],6)
            self.assertFalse(result["interim_scientific_report_complete"])
            with self.assertRaises(ValueError):generate_report(matrix,records,schema(),Path(root)/"actual_report",bootstrap_replicates=20)

    def test_duplicate_and_unaccepted_results(self):
        matrix=[{"group":g,"condition_id":g+"-condition"} for g in "ABC"]
        value=evaluate(perfect());value.update(condition_id="A-condition",accepted=True,synthetic=False)
        value["formal_result_provenance"]={"purpose":"formal_execution","protocol_sha256":"1"*64,"dataset_sha256":"2"*64,"execution_receipt_sha256":"3"*64}
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(ValueError):generate_report(matrix,[value,value],schema(),Path(root)/"duplicate",bootstrap_replicates=20)
            value["accepted"]=False
            result=generate_report(matrix,[value],schema(),Path(root)/"unaccepted",bootstrap_replicates=20)
            self.assertEqual(result["unaccepted_result_records"],1)
            self.assertEqual(result["validated_evaluation_cells"],0)

    def test_completed_invalid_outputs_do_not_block_interim(self):
        matrix=[{"group":g,"condition_id":g+"-condition"} for g in "ABC"]
        records=[]
        predictions=perfect()
        predictions[0]={"example_id":"0","condition_id":"condition","status":"parse_failure","prediction":None}
        for group in "ABC":
            for dataset,split in [("biored","test"),("bc8","bc8")]:
                value=evaluate(predictions,group=group)
                value.update(condition_id=group+"-condition",dataset=dataset,split=split,accepted=True,synthetic=False)
                value["formal_result_provenance"]={"purpose":"formal_execution","protocol_sha256":"1"*64,"dataset_sha256":"2"*64,"execution_receipt_sha256":"3"*64}
                records.append(value)
        with tempfile.TemporaryDirectory(prefix="synthetic_acceptance_") as root:
            result=generate_report(matrix,records,schema(),Path(root)/"all_executed",bootstrap_replicates=20)
            self.assertTrue(result["interim_scientific_report_complete"])
            cells=json.loads((Path(root)/"all_executed/10_completeness_validity.json").read_text())
            self.assertTrue(all(row["execution_complete"] and not row["complete_and_valid"] for row in cells))
            self.assertTrue(all(abs(row["model_invalid_fraction"]-1/3)<1e-12 for row in cells))
            for status in ("missing_prediction","runtime_failure","execution_failure"):
                failed=copy.deepcopy(records)
                bad_predictions=perfect()
                bad_predictions[0]={"example_id":"0","status":status,"prediction":None}
                bad=evaluate(bad_predictions)
                failed[0]["coverage"]=bad["coverage"]
                result=generate_report(matrix,failed,schema(),Path(root)/status,bootstrap_replicates=20)
                self.assertFalse(result["interim_scientific_report_complete"])
                self.assertEqual(result["validated_evaluation_cells"],5)


if __name__=="__main__":unittest.main()
