"""Frozen-schedule verification and deterministic formal planning; no execution."""
from __future__ import annotations
from collections import Counter
from copy import deepcopy

from schema_study.execution.resource_contract import digest, require
from schema_study.execution.resource_workload import combine_manifests

EXPECTED = {"unique_candidates":18725,"presentations":18736,"tail_repeats":11,
            "steps":1171,"input_tokens":79528435,"target_tokens":529136,"total_tokens":80057571}
CONDITIONS = [f"E{e}/P{p}" for e in range(6) for p in range(4)]
POLICY = {"policy":"A","researcher_confirmed":True,"selection":"final_completed_step_1171",
          "development_role":"diagnostic_only","early_stopping":False,"gpu_execution_authorised":False}


def verify_schedule(task, tokens, original, *, expected=None):
    """Read frozen order; never invoke assignment, resampling or exposure analysis."""
    expected = EXPECTED if expected is None else expected
    workload = combine_manifests(task,tokens)
    require(task.get("schedule")=="stratified_once", "Wrong frozen schedule")
    units=task["units"]; items=[i for u in units for i in u["items"]]
    require(all(u["training_steps"]==1 and len(u["items"])==16 for u in units),"Changed optimiser-step composition")
    require(all(u.get("depends_on",[]) == ([] if n==0 else [units[n-1]["unit_id"]]) for n,u in enumerate(units)),"Changed step dependency order")
    require([m["item_id"] for m in tokens["items"]]==[i["item_id"] for i in items],"Measurement order differs")
    pair=lambda i:(i["candidate_id"],i["condition"]["entity"]+"/"+i["condition"]["predicate"])
    n=task["original_presentations"]; tail=task["tail_repeat_presentations"]
    require([(x["candidate_id"],x["condition"]) for x in original]==[pair(i) for i in items[:n]],"Frozen presentation order differs")
    require([pair(i) for i in items[n:]]==[pair(i) for i in items[:tail]],"Unexpected tail repetitions")
    require([bool(i.get("tail_repeat")) for i in items]==[False]*n+[True]*tail,"Tail flags differ")
    require(all(i["condition"]["dataset"]=="biored" and i["condition"]["split"]=="train" and i["condition"]["setting"]=="sft_train" for i in items),"Non-training data in schedule")
    require(all(u["identity"]["seed"]==13 and u["identity"]["prompt"]=="joint-inferable/2.0.0" for u in units),"Protocol changed")
    counts={"unique_candidates":len({i["candidate_id"] for i in items}),"presentations":len(items),"tail_repeats":tail,
            "steps":len(units),"input_tokens":sum(i["input_tokens"] for i in tokens["items"]),"target_tokens":sum(i["target_tokens"] for i in tokens["items"])}
    counts["total_tokens"]=counts["input_tokens"]+counts["target_tokens"]
    require(counts==expected,"Frozen training totals differ")
    return {"passed":True,**counts,"task_identity":digest(task),"token_identity":digest(tokens),
            "ordered_presentations_sha256":digest([i["item_id"] for i in items]),"step_order_sha256":digest([u["unit_id"] for u in units]),
            "policy":POLICY,"loss_reduction":"equal_example_means_microbatch_1","exposure_recomputed":False},workload


def fixed_development(candidates, per_stratum=50):
    """Same dev-only candidate sample across all E/P, with explicit coverage first."""
    require(per_stratum>0,"Empty diagnostic sample")
    dev=[c for c in candidates if c["dataset"]=="biored" and c["split"]=="dev"]
    require(len({c["candidate_id"] for c in dev})==len(dev),"Duplicate development candidate")
    def features(c):
        return {"type:"+c["native_a"],"type:"+c["native_b"],"pair:"+"/".join(sorted((c["native_a"],c["native_b"])))}|{"predicate:"+p for p in c["gold_fine_relations"]}
    picked=[]; reports={}
    for positive in (True,False):
        pool=[c for c in dev if bool(c["gold_fine_relations"])==positive]
        require(len(pool)>=per_stratum,"Insufficient development stratum; no silent rebalance")
        pool.sort(key=lambda c:digest([13,"formal-dev-v1",c["candidate_id"]]))
        required=set().union(*(features(c) for c in pool)); uncovered=set(required); selected=[]
        while uncovered and len(selected)<per_stratum:
            best=max(pool,key=lambda c:len(features(c)&uncovered))
            if not (features(best)&uncovered):break
            selected.append(best);pool.remove(best);uncovered-=features(best)
        selected.extend(pool[:per_stratum-len(selected)])
        picked.extend(selected)
        reports["positive" if positive else "negative"]={"candidates":len(selected),"available_features":sorted(required),"covered_features":sorted(set().union(*(features(c) for c in selected))),"uncovered_features":sorted(uncovered)}
    ids=[c["candidate_id"] for c in picked]
    return {"version":"formal-dev-selection-v1","seed":13,"candidate_ids":ids,"distinct_candidates":len(ids),
            "conditions":CONDITIONS,"requests":len(ids)*24,"strata":reports,"policy":POLICY,
            "same_candidates_all_conditions":True,"selection_uses_only_development_labels":True,
            "candidate_order_identity":digest(ids),"execution_authorised":False}


def inference_shards(task,tokens,*,max_requests=128,max_input_tokens=1_000_000):
    """Keep original request order and every request, including oversized singletons."""
    require(max_requests>0 and max_input_tokens>0,"Invalid shard bounds")
    workload=combine_manifests(task,tokens)
    result=[]
    task_hash,token_hash=digest(task),digest(tokens)
    for source in workload["units"]:
        require(source["kind"]=="inference","Training cannot use inference sharding")
        pending=[];n_tokens=0;offset=0
        def emit(items,start):
            ids=[i["item_id"] for i in items]
            key=digest({"source_task":task_hash,"unit":source["unit_id"],"start":start,"requests":ids})
            setting=items[0]["condition"]["setting"]
            return {"planned_unit_id":key,"kind":"inference","source_unit_id":source["unit_id"],"source_task_sha256":task_hash,"source_tokens_sha256":token_hash,
              "source_identity":source["identity"],"condition":items[0]["condition"],"request_ids":ids,"source_row_start":start,"source_row_stop":start+len(ids),
              "requests":len(ids),"input_tokens":sum(i["input_tokens"] for i in items),"output_tokens":sum(i["output_tokens_max"] for i in items),
              "expected_output_tokens":sum(i["output_tokens_expected"] for i in items),"max_sequence_tokens":max(i["input_tokens"]+i["output_tokens_max"] for i in items),
              "token_sequence_identity":digest([[i["item_id"],i["input_sha256"]] for i in items]),
              "oversized_singleton":len(items)==1 and items[0]["input_tokens"]>max_input_tokens,
              "adapter_binding":"none" if setting=="zero_shot" else "awaiting_actual_formal_adapter","executable":False,
              "output_suffix":setting+"/"+key+"/predictions.PRIVATE.jsonl","retry":"explicit_new_approval_only"}
        for item in source["items"]:
            if pending and (len(pending)==max_requests or n_tokens+item["input_tokens"]>max_input_tokens):
                result.append(emit(pending,offset));offset+=len(pending);pending=[];n_tokens=0
            pending.append(item);n_tokens+=item["input_tokens"]
        if pending:result.append(emit(pending,offset))
    require([r for u in result for r in u["request_ids"]]==[i["item_id"] for u in workload["units"] for i in u["items"]],"Sharding changed scientific population/order")
    return result


def bound_resource_workload(task,tokens,shards,execution_identity):
    """Convert approved bindings back into the ONE Stage 4D workload interface.

    No reservation, submission or budget approval occurs here.
    """
    require(execution_identity.get("adapter") not in {None,"UNTRAINED_SHARED_ADAPTER"},"Actual adapter or explicit none required")
    source=combine_manifests(task,tokens);original=[i for u in task["units"] for i in u["items"]]
    lookup={i["item_id"]:i for i in original}
    require([r for s in shards for r in s["request_ids"]]==[i["item_id"] for i in original],"Shard population/order differs")
    for unit in source["units"]:
        for key in ("model","tokenizer","environment","backend","dataset_version","entity_schema","predicate_schema","prompt","decoding","seed"):
            require(execution_identity[key]==unit["identity"][key],"Scientific identity changed: "+key)
    setting=task["conditions"][0]["setting"]
    require((setting=="zero_shot")== (execution_identity["adapter"]=="none"),"Learning setting/adapter mismatch")
    rebuilt=deepcopy(task)
    rebuilt["units"]=[{"unit_id":s["planned_unit_id"],"kind":"inference","identity":execution_identity,"items":[lookup[r] for r in s["request_ids"]]} for s in shards]
    measured={**tokens,"task_sha256":digest(rebuilt)}
    return combine_manifests(rebuilt,measured)
