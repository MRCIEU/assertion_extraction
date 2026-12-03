"""Opt-in formal training/checkpoint adapter; no execution during preparation."""
from __future__ import annotations
from pathlib import Path

from schema_study.extraction.assistant_loss import assistant_position_loss
from schema_study.preservation.formal_checkpoint import publish_checkpoint, state_header
from schema_study.execution.resource_contract import digest, require

OPTIMIZATION = {"optimizer":"AdamW","learning_rate":1e-4,"optimizer_kwargs":{"betas":(0.9,0.999),"eps":1e-8,"weight_decay":0.01},
                "warmup_ratio":0.1,"schedule":"linear_decay_after_warmup","total_steps":1171,
                "gradient_clip_norm":1.0,"micro_batch_size":1,"effective_batch_size":16,"world_size":1,
                "precision":"bf16","quantization":"none","rank":16,"alpha":32,"dropout":0.05,
                "loss_objective":"mean_of_16_example_target_token_means","adapter_precision":"float32",
                "gradient_checkpointing":True,"attention_implementation":"sdpa","seed":13,"checkpoint_selection_policy":"final"}


def proposed_configuration():
    """Complete proposed fit configuration; runtime identity/approval is separate."""
    from copy import deepcopy
    return {**deepcopy(OPTIMIZATION),"target_modules":["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
            "base_revision":"b968826d9c46dd6066d109eabc6255188de91218","tokenizer_revision":"b968826d9c46dd6066d109eabc6255188de91218",
            "device_policy":"single_gpu","requested_gpus":1,"retain_consumed_prefixes":False,"skip_preflight_checkpoint":True,
            "require_fingerprints":True,"max_epochs":1,"seeds":[13],"loss":"assistant_completion_tokens_only",
            "selection":"final_after_full_stratified_once","checkpoints":["accepted_progress","final"]}


def accumulation_objective(token_loss_sums,target_counts):
    """Pure reference for fixed microbatch 1; not global target-token weighting."""
    require(len(token_loss_sums)==len(target_counts)>0 and all(n>0 for n in target_counts),"Invalid supervised target counts")
    return sum(s/n for s,n in zip(token_loss_sums,target_counts))/len(target_counts)


def checkpoint_sink(root,identity,*,previous_step=0):
    """Callback for production_lora.fit; only serialises already-produced state."""
    last=previous_step
    def publish(_legacy_directory,package):
        nonlocal last
        import torch
        require({str(t.dtype) for t in package["adapter"].values()}=={"torch.float32"},"Actual adapter precision differs from explicit formal configuration")
        require(all(bool(torch.isfinite(t).all()) for t in package["adapter"].values()),"Non-finite adapter checkpoint")
        package={**package,"precision_state":{"base":"bfloat16","adapter":"float32","grad_scaler":None,"autocast":False,"quantization":"none"}}
        path=publish_checkpoint(root,package,identity,lambda path,state:torch.save(state,path),previous_step=last)
        last=package["step"]
        return path
    return publish


def fit_arguments(configuration,identity,*,start_step,end_step,root):
    """No neural import. A guarded Stage 4S caller must supply model and batches.

    On resume pass the FULL frozen microbatch sequence, plus the verified loaded
    state as resume and the freshly loaded base as fresh. fit skips the cursor.
    """
    require(0<=start_step<end_step<=1171,"Invalid global segment boundary")
    require(digest({k:configuration.get(k) for k in OPTIMIZATION})==digest(OPTIMIZATION),"Formal optimisation configuration differs")
    require(configuration.get("total_steps")==1171 and digest(configuration)==identity["configuration"],"Configuration fingerprint differs")
    require(configuration.get("skip_preflight_checkpoint") is True,"Formal immutable sink owns initial checkpoint publication")
    require(configuration.get("base_revision")==identity["base_revision"] and configuration.get("tokenizer_revision")==identity["base_revision"],"Base/tokenizer revision missing")
    require(configuration.get("device_policy")=="single_gpu" and configuration.get("require_fingerprints") is True,"Formal device/fingerprint guards missing")
    return {"configuration":configuration,"steps":end_step,"total_steps":1171,"score_fn":None,"loss_function":assistant_position_loss,
            "output_dir":Path(root)/"runtime_status","fingerprints":{"input":identity["training_manifest"],"configuration":identity["configuration"],
            "formal_identity":digest(identity),"base_revision":identity["base_revision"],"tokenizer_revision":identity["base_revision"]},
            "checkpoint_sink":checkpoint_sink(Path(root)/"accepted_checkpoints",identity,previous_step=start_step),
            "checkpoint_interval_steps":250}
