"""Condition-specific planning over the existing Stage 4D estimator; no ledger."""
from __future__ import annotations
import math
from schema_study.execution.resource_contract import digest, require
from schema_study.execution.resource_workload import estimate_wave


def estimate_unit(unit,scenario,*,checkpoint_count=0):
    require(type(checkpoint_count) is int and checkpoint_count>=0,"Invalid checkpoint overhead count")
    condition_keys={digest(c) for c in unit["conditions"]}
    require(condition_keys <= set(scenario.get("condition_sha256",[])),"Profiling scenario does not cover this condition")
    require(scenario.get("gpus")==1,"Initial formal planning is single GPU")
    require(scenario.get("setting")==unit["conditions"][0]["setting"],"Wrong learning-setting performance")
    for key in ("checkpoint_write_seconds","checkpoint_reload_seconds","adapter_load_seconds"):
        require(isinstance(scenario.get(key),(float,int)) and not isinstance(scenario[key],bool) and math.isfinite(scenario[key]) and scenario[key]>=0,"Missing overhead estimate: "+key)
    estimate=estimate_wave([unit],scenario)
    overhead=checkpoint_count*scenario["checkpoint_write_seconds"]+scenario["checkpoint_reload_seconds"]+scenario["adapter_load_seconds"]
    return {**estimate,"checkpoint_and_adapter_overhead_seconds":overhead,"planning_seconds":math.ceil(estimate["planning_seconds"]+overhead),
            "planning_gpu_hours":(estimate["planning_seconds"]+overhead)/3600,"evidence_kind":scenario["evidence_kind"],"budget_approved":False}


def proposed_waves(units,scenarios,*,max_walltime_seconds,checkpoint_count=0):
    """One bounded unit per proposed wave; retain units lacking suitable evidence."""
    require(type(max_walltime_seconds) is int and max_walltime_seconds>0,"Walltime cap required")
    waves=[]
    for unit in units:
        matching=[s for s in scenarios if s.get("setting")==unit["conditions"][0]["setting"] and {digest(c) for c in unit["conditions"]}<=set(s.get("condition_sha256",[]))]
        require(len(matching)<=1,"Ambiguous throughput scenario")
        if not matching:
            estimate=None;state="awaiting_profile"
        else:
            estimate=estimate_unit(unit,matching[0],checkpoint_count=checkpoint_count)
            state="requires_smaller_execution_unit" if estimate["planning_seconds"]>max_walltime_seconds else "proposed_not_approved"
        waves.append({"unit_id":unit["unit_id"],"conditions":unit["conditions"],"requests":unit["requests"],"training_steps":unit["training_steps"],
                      "max_walltime_seconds":max_walltime_seconds,"max_gpu_reservation_seconds":max_walltime_seconds,"gpus":1,"concurrency":1,
                      "automatic_retry":False,"automatic_requeue":False,"estimate":estimate,"state":state,"execution_authorised":False})
    require(len(waves)==len(units),"A condition was silently removed")
    return waves


def training_segments(task,*,planning_steps=250):
    """Contiguous existing steps only. Smaller measured allocation boundaries may split these."""
    require(type(planning_steps) is int and 1<=planning_steps<=300,"Invalid planning step interval")
    require(task["schedule"]=="stratified_once" and len(task["units"])==1171,"Wrong frozen training schedule")
    result=[]
    for start in range(0,1171,planning_steps):
        end=min(start+planning_steps,1171);units=task["units"][start:end]
        result.append({"start_step":start,"end_step":end,"steps":end-start,"presentation_start":start*16,"presentation_stop":end*16,
                       "frozen_unit_ids":[u["unit_id"] for u in units],"order_sha256":digest([i["item_id"] for u in units for i in u["items"]]),
                       "execution_authorised":False,"requires_fresh_process_resume_validation":start>0,
                       "boundary_basis":"planning_250_steps_subject_to_measured_walltime_and_checkpoint_overhead"})
    return result
