"""Hand-calculated synthetic fixtures for the shared formal evaluator."""
import copy
import json
import unittest

from schema_study.extraction_evaluation.joint_scoring import adapt_prediction, evaluate_condition, project_target, projection_maps


def schema():
    return {"levels":[
        {"level_id":"ROOT","categories":[{"category_id":"root","label":"Entity","parent_id":None}]},
        {"level_id":"NATIVE","categories":[{"category_id":"gene","label":"Gene","parent_id":"root"},{"category_id":"disease","label":"Disease","parent_id":"root"}]},
        {"level_id":"REFINED","categories":[{"category_id":"coding","label":"Coding","parent_id":"gene"},{"category_id":"tumour","label":"Tumour","parent_id":"disease"}]}],
        "predicate_levels":[
        {"level_id":"RELATED","categories":[{"label":"Related","fine_members":["positive","negative"]}]},
        {"level_id":"POLARITY","categories":[{"label":"Positive","fine_members":["positive"]},{"label":"Negative","fine_members":["negative"]}]}]}


def gold():
    return [{"example_id":str(i),"candidate_id":"candidate"+str(i),"condition_id":"condition","document_id":"doc"+str(i),"dataset":"biored","split":"test","entity_a_id":"g"+str(i),"entity_b_id":"d"+str(i),"source_sha256":"s"+str(i),
             "target":{"entity_a_type":"Gene","entity_b_type":"Disease","relations":relations}}
            for i,relations in enumerate((["Positive"],[],["Negative","Positive"]))]


def perfect(rows=None):
    return [{"example_id":r["example_id"],"condition_id":r["condition_id"],"prediction":copy.deepcopy(r["target"])} for r in (gold() if rows is None else rows)]


def evaluate(predictions, rows=None, **kwargs):
    return evaluate_condition(gold() if rows is None else rows,predictions,schema(),"NATIVE","POLARITY",**kwargs)


class EvaluationTests(unittest.TestCase):
    def test_perfect_and_all_adapters(self):
        expected=None
        for group in "ABC":
            predictions=perfect()
            if group in "AB":
                predictions=[{**{k:v for k,v in p.items() if k!="prediction"},"raw_output":json.dumps(p["prediction"])} for p in predictions]
            value=evaluate(predictions,group=group)
            self.assertEqual(value["metrics"]["strict_assertion"]["f1"],1)
            self.assertEqual(value["metrics"]["predicate_classification"]["micro"]["support"],3)
            self.assertEqual(value["metrics"]["entity_argument_accuracy"],1)
            self.assertTrue(value["coverage"]["complete_and_valid"])
            if expected is not None:self.assertEqual(expected,value["metrics"])
            expected=value["metrics"]

    def test_wrong_empty_missing_and_denominators(self):
        preds=perfect()
        preds[0]["prediction"]["relations"]=["Negative"]
        value=evaluate(preds)
        # Correct two assertions on example 2; wrong extra Negative / missing Positive on example 0.
        self.assertEqual(value["metrics"]["predicate_classification"]["micro"]["tp"],2)
        self.assertAlmostEqual(value["metrics"]["strict_assertion"]["f1"],2/3)
        macro=value["metrics"]["predicate_classification"]["macro_gold_supported"]
        self.assertAlmostEqual(macro["precision"],.75)
        self.assertAlmostEqual(macro["recall"],.75)
        self.assertAlmostEqual(macro["f1"],2/3)
        self.assertAlmostEqual(value["metrics"]["joint_exact_accuracy"],2/3)
        empty=[{**p,"prediction":{**p["prediction"],"relations":[]}} for p in perfect()]
        valid=evaluate(empty)
        missing=evaluate([])
        self.assertEqual(valid["metrics"]["strict_assertion"]["fn"],3)
        self.assertEqual(missing["metrics"]["strict_assertion"]["fn"],3)
        self.assertEqual(valid["coverage"]["valid_negative"] if "valid_negative" in valid["coverage"] else valid["coverage"]["statuses"]["valid_negative"],3)
        self.assertEqual(missing["coverage"]["missing_prediction"],3)
        self.assertEqual(missing["metrics"]["entity_argument_accuracy"],0)
        self.assertAlmostEqual(valid["metrics"]["joint_exact_accuracy"],1/3)
        self.assertEqual(missing["metrics"]["joint_exact_accuracy"],0)

    def test_completely_incorrect(self):
        preds=perfect()
        for p in preds:
            p["prediction"]={"entity_a_type":"Disease","entity_b_type":"Gene","relations":["Negative"] if p["example_id"]=="0" else ["Positive"] if p["example_id"]=="1" else []}
        value=evaluate(preds)
        self.assertEqual(value["metrics"]["strict_assertion"]["f1"],0)
        self.assertEqual(value["metrics"]["entity_argument_accuracy"],0)

    def test_duplicate_outputs_abstain(self):
        preds=perfect()
        preds.append(copy.deepcopy(preds[0]))
        value=evaluate(preds)
        self.assertEqual(value["coverage"]["duplicate_prediction"],1)
        self.assertEqual(value["coverage"]["duplicate_records"],1)
        self.assertEqual(value["metrics"]["strict_assertion"]["fn"],1)
        self.assertFalse(value["coverage"]["complete_and_valid"])

    def test_invalid_labels_duplicate_relations_and_parse(self):
        preds=perfect()
        preds[0]["prediction"]["entity_a_type"]="Unknown"
        preds[1]["prediction"]["relations"]=["Positive","Positive"]
        preds[2]={"example_id":"2","raw_output":"not json"}
        value=evaluate(preds)
        self.assertEqual(value["coverage"]["invalid_label_or_shape"],2)
        self.assertEqual(value["coverage"]["parse_failure"],1)
        self.assertEqual(value["coverage"]["valid"],0)
        self.assertTrue(value["coverage"]["execution_complete"])
        self.assertFalse(value["coverage"]["complete_and_valid"])
        self.assertEqual(value["coverage"]["model_invalid_fraction"],1)

    def test_identity_and_extra_records(self):
        preds=perfect()
        preds[0]["condition_id"]="wrong"
        preds.append({"example_id":"outside","prediction":gold()[0]["target"]})
        value=evaluate(preds)
        self.assertEqual(value["coverage"]["identity_mismatch"],1)
        self.assertEqual(value["coverage"]["extra_prediction_examples"],1)
        with self.assertRaises(ValueError):evaluate([],rows=gold()+[gold()[0]])

    def test_types_wrong_keep_predicate_correct(self):
        preds=perfect()
        preds[0]["prediction"]["entity_a_type"]="Disease"
        value=evaluate(preds)
        self.assertEqual(value["metrics"]["predicate_classification"]["micro"]["f1"],1)
        self.assertAlmostEqual(value["metrics"]["strict_assertion"]["f1"],2/3)
        self.assertAlmostEqual(value["metrics"]["entity_argument_accuracy"],5/6)

    def test_undirected_endpoint_reversal(self):
        preds=perfect()
        preds[0].update(entity_a_id="d0",entity_b_id="g0")
        preds[0]["prediction"].update(entity_a_type="Disease",entity_b_type="Gene")
        value=evaluate(preds)
        self.assertEqual(value["metrics"]["strict_assertion"]["f1"],1)
        # Swapping type predictions without reversing the explicit endpoints is wrong.
        preds[0].pop("entity_a_id");preds[0].pop("entity_b_id")
        self.assertAlmostEqual(evaluate(preds)["metrics"]["strict_assertion"]["f1"],2/3)

    def test_projection_and_root_typing(self):
        value=evaluate(perfect(),common_level=("ROOT","RELATED"))
        self.assertEqual(value["metrics"]["strict_assertion"]["support"],2)
        self.assertEqual(value["metrics"]["strict_assertion"]["f1"],1)
        self.assertIsNone(value["metrics"]["entity_argument_accuracy"])
        self.assertIsNone(value["task_scope"]["entity_identification_metric"])
        self.assertIsNone(value["task_scope"]["end_to_end_ner_re_metric"])
        maps=projection_maps(schema(),"REFINED","NATIVE","POLARITY","RELATED")
        self.assertEqual(project_target({"entity_a_type":"Coding","entity_b_type":"Tumour","relations":[]},maps),{"entity_a_type":"Gene","entity_b_type":"Disease","relations":[]})
        with self.assertRaises(ValueError):projection_maps(schema(),"ROOT","REFINED","RELATED","POLARITY")
        with self.assertRaises(ValueError):projection_maps(schema(),"NATIVE","ROOT","RELATED","POLARITY")

    def test_execution_failure_not_negative(self):
        value=evaluate([{"example_id":"0","status":"runtime_failure","prediction":gold()[0]["target"]}])
        self.assertEqual(value["coverage"]["runtime_failure"],1)
        self.assertEqual(value["coverage"]["missing_prediction"],2)
        self.assertEqual(value["coverage"]["valid"],0)
        self.assertFalse(value["coverage"]["execution_complete"])

    def test_length_terminated_output_is_executed_outcome(self):
        predictions=perfect()
        predictions[0]={"example_id":"0","condition_id":"condition","status":"incomplete_output","prediction":None}
        result=evaluate(predictions)
        self.assertTrue(result["coverage"]["execution_complete"])
        self.assertFalse(result["coverage"]["complete_and_valid"])
        self.assertAlmostEqual(result["coverage"]["model_invalid_fraction"],1/3)
        self.assertEqual(result["metrics"]["strict_assertion"]["fn"],1)

    def test_status_disagreement_and_unknown_label(self):
        row={"example_id":"x","status":"valid_negative","prediction":gold()[0]["target"]}
        self.assertEqual(adapt_prediction(row,"C",["Gene","Disease"],["Positive","Negative"])["status"],"invalid_label_or_shape")
        with self.assertRaises(ValueError):adapt_prediction(row,"few_shot",["Gene"],["Positive"])

    def test_malformed_rows_are_counted(self):
        value=evaluate(perfect()+[None,"bad",{"unrelated":"metadata"}])
        self.assertEqual(value["coverage"]["malformed_records"],3)
        self.assertEqual(value["coverage"]["valid"],3)
        self.assertFalse(value["coverage"]["complete_and_valid"])

    def test_repeated_document_units_remain_clustered(self):
        rows=gold()
        rows[1]["document_id"]=rows[0]["document_id"]
        value=evaluate(perfect(rows),rows=rows)
        self.assertEqual(len(value["per_document"]),2)
        self.assertEqual(sorted(d["expected"] for d in value["per_document"].values()),[1,2])


if __name__=="__main__":unittest.main()
