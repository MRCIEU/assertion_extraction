"""Complete frozen-population prediction and actual-adapter acceptance interfaces."""
from __future__ import annotations
from collections import Counter
import json
from pathlib import Path

from schema_study.execution.bp1_execution import digest as file_digest
from schema_study.design.joint_contract import parse_output, prediction_record
from schema_study.extraction_evaluation.joint_evaluation import evaluate, common_space
from schema_study.execution.resource_contract import digest, require

STATUSES={"valid_positive","valid_negative","parse_failure","invalid_label_or_shape","incomplete_output","runtime_failure","missing_prediction"}


def ledger_record(request,reference,result,execution,entity_labels,predicate_labels):
    """Use the strict existing producer; preserve the actual finish reason."""
    status=result.get("execution_status","completed")
    finish=result.get("finish_reason")
    require(finish is not None or status!="completed","Completed backend result needs actual finish reason")
    row=prediction_record(request,reference,result.get("raw"),execution,entity_labels,predicate_labels,
                          execution_status=status,complete=finish=="eos",input_tokens=result.get("prompt_tokens"),output_tokens=result.get("completion_tokens"))
    return {**row,"generated_ids":result.get("generated_ids"),"eos_token_ids":result.get("eos_token_ids"),"finish_reason":finish,"runtime_error_code":result.get("error_code"),"automatic_retry":False}


def completeness(references,predictions,*,entity_labels,predicate_labels,expected_execution):
    gold={r["request_id"]:r for r in references};rows={r["request_id"]:r for r in predictions}
    require(len(gold)==len(references) and len(rows)==len(predictions),"Duplicate request/final status")
    require(set(rows)<=set(gold),"Unexpected prediction identity")
    accepted=[];missing=[]
    for rid,ref in gold.items():
        if rid not in rows:
            missing.append(rid);accepted.append({"request_id":rid,"status":"missing_prediction","prediction":None});continue
        row=rows[rid]
        for key in ("candidate_id","condition","schema_id","population_id","prompt_sha256","prompt_version"):
            if key in ref:require(row.get(key)==ref[key],"Prediction/reference binding differs: "+key)
        require(row.get("execution")==expected_execution[rid],"Execution identity or resource provenance differs")
        require(row.get("status") in STATUSES-{"missing_prediction"},"Stored prediction has an invalid final status")
        execution_status=row.get("execution_status")
        require(execution_status is not None,"Execution status missing")
        complete=row.get("finish_reason")=="eos"
        require(execution_status!="completed" or row.get("finish_reason") is not None,"Missing actual finish reason")
        parsed=parse_output(row.get("raw_output"),entity_labels,predicate_labels,execution_status=execution_status,complete=complete)
        require(parsed["status"]==row["status"] and parsed["prediction"]==row.get("prediction"),"Stored status/prediction differs from strict parser")
        require(row.get("output_complete")==complete,"Completion flag differs from finish reason")
        accepted.append(row)
    statuses=Counter(r["status"] for r in accepted)
    return {"expected":len(gold),"stored":len(rows),"statuses":dict(statuses),"missing_request_ids":missing,
            "stored_rows_sha256":digest(predictions),
            "all_expected_accounted_for":sum(statuses.values())==len(gold),"execution_complete":not missing,
            "scientific_correctness_evaluated":False,"automatic_retry":False},accepted


def accepted_unit_receipt(unit,ledger_path,report,execution_binding):
    """Only fully accounted units are reusable; invalid predictions still count."""
    require(report["execution_complete"] and report["expected"]==unit["requests"],"Incomplete unit cannot be reused")
    require(execution_binding.get("adapter") not in {None,"UNTRAINED_SHARED_ADAPTER"},"Adapter identity unresolved")
    path=Path(ledger_path);require(path.is_file(),"Prediction ledger missing")
    records=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    require(digest(records)==report["stored_rows_sha256"],"Ledger differs from validated rows")
    require([r["request_id"] for r in records]==unit["request_ids"],"Published ledger order/population differs")
    return {"version":"formal-unit-acceptance-v1","planned_unit_id":unit["planned_unit_id"],"request_ids_sha256":digest(unit["request_ids"]),
            "token_sequence_identity":unit["token_sequence_identity"],"execution_binding":execution_binding,"execution_binding_sha256":digest(execution_binding),
            "ledger":{"path":str(path),"sha256":file_digest(path)},"statuses":report["statuses"],"requests":report["expected"],
            "scientific_correctness_required_for_reuse":False}


def reusable_unit(receipt,unit,execution_binding):
    require(receipt["version"]=="formal-unit-acceptance-v1" and receipt["planned_unit_id"]==unit["planned_unit_id"],"Different unit")
    require(receipt["execution_binding"]==execution_binding and receipt["execution_binding_sha256"]==digest(execution_binding),"Different execution binding")
    require(receipt["request_ids_sha256"]==digest(unit["request_ids"]) and receipt["token_sequence_identity"]==unit["token_sequence_identity"],"Changed scientific work")
    require(file_digest(Path(receipt["ledger"]["path"]))==receipt["ledger"]["sha256"],"Accepted ledger changed")
    require(sum(receipt["statuses"].values())==unit["requests"] and not receipt["statuses"].get("missing_prediction",0),"Incomplete accepted unit")
    return True


def evaluate_condition(references,predictions,schema,candidates,condition):
    """No statistics or model inference. Reuse the accepted conventional metrics."""
    from schema_study.execution.integrated_acceptance import typing_breakdown
    e,p=condition.split("/");entities=next(x["categories"] for x in schema["levels"] if x["level_id"]==e)
    predicates=next(x["categories"] for x in schema["predicate_levels"] if x["level_id"]==p)
    require(all(r["condition"]==condition for r in references),"Mixed condition evaluation")
    result=evaluate(references,predictions,[c["label"] for c in entities],[c["label"] for c in predicates],entity_level=e)
    result["breakdown"]=None if e=="E0" else typing_breakdown(references,predictions,entities,candidates)
    result["common_spaces"]={}
    for target_e in [f"E{i}" for i in range(int(e[1:])+1)]:
        for target_p in [f"P{i}" for i in range(int(p[1:])+1)]:
            if (target_e,target_p)==(e,p):continue
            gs=[{**r,"target":common_space(schema,r["target"],e,target_e,p,target_p)} for r in references]
            ps=[{**r,"prediction":common_space(schema,r["prediction"],e,target_e,p,target_p) if r.get("prediction") is not None and r["status"] in ("valid_positive","valid_negative") else None} for r in predictions]
            el=next(x["categories"] for x in schema["levels"] if x["level_id"]==target_e);pl=next(x["categories"] for x in schema["predicate_levels"] if x["level_id"]==target_p)
            result["common_spaces"][target_e+"/"+target_p]=evaluate(gs,ps,[c["label"] for c in el],[c["label"] for c in pl],entity_level=target_e)
    result["source_ledger_population_fixed"]=True
    return result


def validate_formal_adapter(manifest,expected,root):
    """A real SHA inventory is mandatory; no smoke/placeholder adapter fallback."""
    require(manifest.get("version")=="formal-adapter-v1" and manifest.get("role")=="formal_final","Not a formal final adapter")
    require(manifest.get("accepted") is True and manifest.get("synthetic") is False,"Adapter is unaccepted or synthetic")
    require(manifest.get("completed_steps")==1171 and manifest.get("presentations")==18736,"Incomplete training schedule")
    require(manifest.get("policy")=="A" and manifest.get("checkpoint_step")==1171,"Policy A final checkpoint required")
    require(manifest.get("identity")==expected,"Adapter/base/schedule/configuration/code/environment mismatch")
    for key in ("base_model","base_revision","base_files_sha256","training_manifest","configuration","repository_commit","environment","dataset","schema","prompt"):
        require(expected.get(key) not in (None,"","UNTRAINED_SHARED_ADAPTER"),"Unresolved adapter identity")
    require(manifest.get("checkpoint_receipt_sha256") and manifest.get("training_acceptance_sha256"),"Final accepted training/checkpoint receipts absent")
    root=Path(root);files=manifest.get("files",{})
    require({"adapter_config.json","adapter_model.safetensors"}<=set(files),"Standard PEFT adapter files missing")
    require(set(files)=={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and p.name!='formal_adapter_manifest.json'},"Adapter inventory is not complete")
    for name,sha in files.items():
        path=root/name;require(Path(name).name==name and path.is_file() and not path.is_symlink() and file_digest(path)==sha,"Missing or corrupted adapter file")
    cfg=json.loads((root/"adapter_config.json").read_text())
    require(cfg.get("peft_type")=="LORA" and cfg.get("r")==16 and cfg.get("lora_alpha")==32 and cfg.get("lora_dropout")==0.05,"Adapter architecture differs")
    require(cfg.get("base_model_name_or_path")==manifest.get("base_model_name_or_path") and manifest.get("base_model_name_or_path"),"PEFT base reference differs")
    require(manifest.get("load_strategy")=="peft_unmerged_single_gpu","Unapproved adapter loading strategy")
    from schema_study.preservation.formal_checkpoint import inspect_checkpoint
    checkpoint_ref=manifest["checkpoint_receipt"];acceptance_ref=manifest["training_acceptance"]
    require(file_digest(Path(checkpoint_ref["path"]))==checkpoint_ref["sha256"]==manifest["checkpoint_receipt_sha256"],"Checkpoint receipt changed")
    checkpoint=inspect_checkpoint(Path(checkpoint_ref["path"]).parent,expected)
    require(checkpoint["completed_steps"]==1171 and checkpoint["primary_checkpoint"] is True,"Final checkpoint missing")
    require(file_digest(Path(acceptance_ref["path"]))==acceptance_ref["sha256"]==manifest["training_acceptance_sha256"],"Training acceptance changed")
    accepted=json.loads(Path(acceptance_ref["path"]).read_text())
    require(accepted.get("accepted") is True and accepted.get("completed_steps")==1171 and accepted.get("identity_sha256")==digest(expected),"Formal training was not accepted")
    return digest(manifest)


def load_accepted_adapter(binding,base_model,manifest,expected,root):
    """Future integrated SFT evaluation hook; no merge, fallback or new budget."""
    require(all(getattr(binding,k,False) for k in ("claimed","assets_validated","allocation_validated","task_validated","loaded")),"Integrated execution gates incomplete")
    require(binding.plan["mode"].startswith("inference"),"Adapter evaluation requires inference mode")
    adapter_sha=validate_formal_adapter(manifest,expected,root)
    require(binding.proposal["identity"]["adapter"]==adapter_sha,"Approved adapter identity differs")
    from schema_study.execution.resource_contract import validate_approval
    from schema_study.execution.bp1_execution import manifest_check
    validate_approval(binding.refs["approval"]);manifest_check(binding.plan,execute=True)
    from peft import PeftModel
    model=PeftModel.from_pretrained(base_model,str(root),is_trainable=False,local_files_only=True,autocast_adapter_dtype=True)
    model.eval()
    return model
