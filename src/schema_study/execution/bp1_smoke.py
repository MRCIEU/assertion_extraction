"""Bounded single-GPU measurements; imported neural libraries only after gates.

This module reuses production generation, masking and LoRA optimisation. It
does not submit jobs, retry requests, choose schemas or allocate a budget.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from schema_study.execution.bp1_execution import require


def timing_identity(row):
    """Source processing has a method identity, not an extraction schema condition."""
    if 'semantic_request' in row:
        if row.get('method') == 'paired_finding':
            from schema_study.source_grounded.finding_protocol import VERSION
            require(row.get('semantic_binding')==row['semantic_request']['protocol']['version']==VERSION,
                    'Unknown paired inventory binding')
            return dict(request_id=row['request_id'],task_kind='semantic_evaluation',
                        method=row['semantic_request']['protocol']['kind'])
        if row.get('method') == 'fixed_evidence':
            from schema_study.source_grounded.statement_protocol import VERSION
            require(row.get('semantic_binding')==VERSION, 'Unknown semantic binding')
            return dict(request_id=row['request_id'],task_kind='semantic_evaluation',
                        method=row['semantic_request']['protocol']['kind'])
        from schema_study.semantics.semantic_runtime import PROTOCOLS
        require(row.get('method') in PROTOCOLS, 'Unknown source-processing method')
        return {'request_id':row['request_id'],'task_kind':'source_processing','method':row['method']}
    return {'request_id':row['request_id'],'condition':row['condition']}


def check_population(mode, rows, limits):
    require(rows, "Empty smoke population")
    ids = [r["request_id"] for r in rows]
    require(len(ids) == len(set(ids)), "Duplicate request identity")
    if mode.startswith("inference"):
        require(len(rows) <= limits["max_requests"], "Request bound exceeded")
        counts = [r["input_tokens"] for r in rows]
        require(all(type(n) is int and n > 0 and n + limits["max_new_tokens"] <= limits["max_sequence_tokens"] for n in counts), "Inference context bound exceeded")
        require(sum(counts) <= limits["max_total_input_tokens"], "Input token bound exceeded")
        return sum(counts)
    require(len(rows) % limits["micro_batch_size"] == 0, "Partial training micro-batch forbidden")
    for row in rows:
        require(0 < row["prompt_tokens"] < len(row["input_ids"]) <= limits["max_sequence_tokens"], "Invalid assistant boundary or length")
        require(all(type(token) is int and token >= 0 for token in row["input_ids"]), "Invalid token IDs")
    presentations = limits["max_steps"] * 16
    require(len(rows) <= limits["max_examples"] and presentations <= limits["max_examples"], "Training presentation bound exceeded")
    tokens = sum(len(rows[i % len(rows)]["input_ids"]) for i in range(presentations))
    require(tokens <= limits["max_total_input_tokens"], "Training token bound exceeded")
    return tokens


def execute_backend(plan, rows, bindings, output: Path):
    """Called by the integrated runtime after Stage 4D has claimed its reservation.

    bindings.load_assets must use Stage 4B prepared_qwen.load_verified_model
    and load_tokenizer, with no implicit downloads or alternate checkpoint.
    """
    import torch

    from schema_study.execution.smoke_observation import gpu_process_memory, training_audit
    observation = getattr(bindings, "observation", None)
    def stage(name, **values):
        if observation is not None: observation.stage(name, **values)
    def detail(name, row):
        with (output/name).open("a") as handle:
            handle.write(json.dumps(row,allow_nan=False)+"\n"); handle.flush()
    limits = plan["limits"]
    training = plan["mode"].startswith("lora")
    expected_tokens = check_population(plan["mode"], rows, limits)
    # Validate observation metadata before loading weights or generating any output.
    if not training:
        for row in rows:timing_identity(row)
    torch.manual_seed(13)
    torch.cuda.manual_seed_all(13)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    stage("model_loading")
    model, tokenizer = bindings.load_assets(training=training)
    stage("model_loaded", load_stages=getattr(bindings,"load_measurements",{}), **gpu_process_memory())
    torch.cuda.synchronize()
    loaded = time.perf_counter()
    metrics = {"empirical": True, "model_load_seconds": loaded-started, "seed": 13, "maximum_supported_sequence_length": None, "maximum_supported_micro_batch": None, "capacity_claim": "Only the fixed tested setting can be established; no search performed."}
    metrics.update(load_stages=getattr(bindings,"load_measurements",{}),
                   preflight_checkpoint_verification_seconds=getattr(bindings,"checkpoint_verification_seconds",None),
                   diagnostics_included_in_timing=True,formal_performance_claim=False)
    if not training:
        from schema_study.extraction.production_inference import transformers_generate

        # Retokenise with the verified tokenizer before the first request.
        for row in rows:
            require(len(tokenizer.encode(row["prompt"], add_special_tokens=False)) == row["input_tokens"], "Stage 4A/B token count mismatch")
        ledger = output/"predictions.PRIVATE.jsonl"
        valid_format = valid_category = input_tokens = output_tokens = 0
        batches = []
        model.eval()
        with ledger.open("x") as handle:
            for start in range(0, len(rows), limits["micro_batch_size"]):
                budget=getattr(bindings,'allocation_time',None)
                if budget and not budget.can_start('source_request',120):
                    from schema_study.execution.allocation_time import PlannedStop
                    raise PlannedStop('Source validation stopped before a new request; incomplete outputs retained')
                batch = rows[start:start+limits["micro_batch_size"]]
                stage("inference_request", request_index=start, sequence_tokens=batch[0]["input_tokens"])
                torch.cuda.synchronize()
                begin = time.perf_counter()
                results = transformers_generate(model, tokenizer, [r["prompt"] for r in batch], limits["max_new_tokens"], 0.0, 1)
                torch.cuda.synchronize()
                duration = time.perf_counter()-begin
                if budget:budget.observe('source_request',duration)
                batches.append({"requests":len(batch),"seconds":duration,"capacity":limits["micro_batch_size"]})
                require(len(results) == len(batch), "Backend omitted requests")
                for row, result in zip(batch, results):
                    require(result["completion_tokens"] <= limits["max_new_tokens"], "Output bound exceeded")
                    require(result["prompt_tokens"] == row["input_tokens"], "Backend input token count changed")
                    complete = result.get("finish_reason") == "eos"
                    parsed = bindings.classify_output(row, result["raw"], complete=complete)
                    require(type(parsed.get("format_valid")) is bool and type(parsed.get("category_valid")) is bool, "Stage 4A validity interface missing")
                    valid_format += parsed["format_valid"]
                    valid_category += parsed["category_valid"]
                    input_tokens += result["prompt_tokens"]
                    output_tokens += result["completion_tokens"]
                    handle.write(json.dumps({**bindings.prediction_metadata(row), **result, "validation":parsed, "status":parsed["status"], "prediction":parsed["prediction"], "execution_status":"completed", "output_complete":complete,"batch_elapsed_seconds":duration,"request_elapsed_seconds":duration if len(batch)==1 else None})+"\n")
                    handle.flush()
                    detail("request_timing.PRIVATE.jsonl", {**timing_identity(row),"input_tokens":row["input_tokens"],"output_tokens":result["completion_tokens"],"elapsed_seconds":duration if len(batch)==1 else None,"finish_reason":result.get("finish_reason"),"parsing_status":parsed["status"],**gpu_process_memory()})
        elapsed = sum(b["seconds"] for b in batches)
        metrics.update({"requests":len(rows),"input_tokens":input_tokens,"output_tokens":output_tokens,"generation_seconds":elapsed,"requests_per_second":len(rows)/elapsed,"output_tokens_per_generation_second":output_tokens/elapsed,"format_valid_rate":valid_format/len(rows),"valid_category_prediction_rate":valid_category/len(rows),"batches":batches,"batch_slot_utilisation":len(rows)/(len(batches)*limits["micro_batch_size"]),"prefill_tokens_per_second":None,"decoding_tokens_per_second":None,"prefix_caching":{"status":"not_supported_by_this_transformers_path","measured":False}})
    else:
        from schema_study.extraction.production_lora import collate_rows, fit, production_configuration, restore_into_new_model
        from schema_study.extraction.assistant_loss import assistant_position_loss
        # Reuse production prompt/padding masking, rather than a second collator.
        # The binding has verified this exact cyclic presentation order.
        presentations = [rows[i % len(rows)] for i in range(limits["max_steps"] * 16)]
        batches = [collate_rows(presentations[i:i+limits["micro_batch_size"]]) for i in range(0,len(presentations),limits["micro_batch_size"])]
        for row in rows:
            require(row["eos_id"] in row["input_ids"][row["prompt_tokens"]:], "Assistant EOS supervision missing")
        for batch in batches:
            for i, boundary in enumerate(batch["prompt_tokens"]):
                require(bool((batch["labels"][i,:boundary] == -100).all()), "Prompt tokens exposed to loss")
                require(bool((batch["labels"][i][batch["attention_mask"][i] == 0] == -100).all()), "Padding exposed to loss")
                require(bool((batch["labels"][i,1:] != -100).any()), "No assistant loss tokens")
        configuration = production_configuration(micro_batch_size=limits["micro_batch_size"], effective_batch_size=16, world_size=1, device_policy="single_gpu", requested_gpus=1, retain_consumed_prefixes=False, skip_preflight_checkpoint=False, require_fingerprints=True)
        configuration["gradient_checkpointing"] = True
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        model.train()
        audit = {}
        def initialized(m):
            audit.update(training_audit(m))
            detail("training_audit.PRIVATE.jsonl", audit)
            stage("training", **audit)
        selected_records=[]; micro_records=[]; updates=[]; before=[]
        def selected(record):
            require(record["selected_positions"] < record["sequence_tokens"], "Dense logits fallback")
            selected_records.append(record)
            detail("selected_logits.PRIVATE.jsonl", {"presentation":len(selected_records),**record})
        def loss_function(m,batch):
            return assistant_position_loss(m,batch,observer=selected)
        def micro(record):
            micro_records.append(record)
            detail("microbatch_timing.PRIVATE.jsonl",record)
        def update(phase,m,step,accumulation,learning_rates):
            nonlocal before
            parameters=[p for p in m.parameters() if p.requires_grad]
            if phase=="before":
                require(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in parameters), "Missing or nonfinite LoRA gradients")
                require(any(bool(p.grad.ne(0).any()) for p in parameters), "All LoRA gradients are zero")
                before=[p.detach().clone() for p in parameters]
            else:
                changed=sum(not torch.equal(p.detach(),old) for p,old in zip(parameters,before))
                require(all(bool(torch.isfinite(p).all()) for p in parameters), "Nonfinite parameters after optimiser step")
                nonzero_lr = any(rate != 0 for rate in learning_rates)
                require(changed>0 if nonzero_lr else changed==0, "Parameter change inconsistent with applied learning rate")
                before=[]
                record={"step":step,"gradient_accumulation":accumulation,"finite_nonzero_gradients":True,"learning_rates":learning_rates,"optimizer_step_executed":True,"nonzero_parameter_update":changed>0,"changed_parameter_tensors":changed,**gpu_process_memory()}
                updates.append(record);detail("optimizer_updates.PRIVATE.jsonl",record)
        times = []; checkpoint_records = []
        def checkpoint(record):
            checkpoint_records.append(record)
            detail("checkpoint_timing.PRIVATE.jsonl",record)
        result = fit(model,batches,configuration=configuration,steps=limits["max_steps"],output_dir=output/"checkpoint",fingerprints={"input":plan["manifests"]["task"]["sha256"],"configuration":plan["execution_id"]},step_observer=times.append,loss_function=loss_function,batch_observer=micro,initialization_observer=initialized,optimizer_step_observer=update,checkpoint_observer=checkpoint)
        # fit already validates writing and reading a finite adapter checkpoint.
        # Restore into the existing base without taking another optimiser step.
        stage("checkpoint_readback")
        readback_started = time.perf_counter()
        saved = torch.load(output/"checkpoint"/"adapter_checkpoint.pt",map_location="cpu",weights_only=False)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4)
        restored, _ = restore_into_new_model(saved,model,optimizer,expected={"input":plan["manifests"]["task"]["sha256"],"configuration":plan["execution_id"],"total_steps":limits["max_steps"]},load_optimizer=True)
        readback_seconds = time.perf_counter()-readback_started
        require(restored == result["steps"], "Checkpoint restore step mismatch")
        require(result["steps"] == limits["max_steps"], "Smoke stopped before required optimiser steps")
        require(len(micro_records)==len(selected_records)==result["steps"]*16, "Training presentation accounting differs")
        (output/"checkpoint"/"SMOKE_ONLY.PRIVATE.json").write_text(json.dumps({"formal_evaluation_prohibited":True,"fresh_process_resume_verified":False,"execution_id":plan["execution_id"]})+"\n")
        metrics.update(checkpoint_measurements=checkpoint_records,checkpoint_readback_seconds=readback_seconds,learning_rates=result["learning_rates"],training_audit=audit,selected_logits_verified=True,dense_logits_fallback=False,optimizer_updates=updates,supervised_target_tokens=sum(x["supervised_tokens"] for x in selected_records),microbatch_measurements=len(micro_records))
        actual_presentations = result["steps"]*16
        actual_tokens = sum(len(rows[i % len(rows)]["input_ids"]) for i in range(actual_presentations))
        require(metrics['supervised_target_tokens'] == sum(len(rows[i % len(rows)]['input_ids'])-rows[i % len(rows)]['prompt_tokens'] for i in range(actual_presentations)), "Actual assistant supervision count differs")
        elapsed = sum(times)
        metrics.update({"optimiser_steps":result["steps"],"optimiser_step_seconds":times,"gradient_accumulation":result["accumulation"],"assistant_mask_verified":True,"checkpoint_written_and_state_reloaded":True,"fresh_process_reload_measured":False,"training_presentations":actual_presentations,"training_tokens":actual_tokens,"training_tokens_per_second":actual_tokens/elapsed if elapsed else None,"tested_sequence_length":max(len(r["input_ids"]) for r in rows),"tested_micro_batch":limits["micro_batch_size"],"planned_training_token_ceiling":expected_tokens})
    torch.cuda.synchronize()
    metrics.update({"peak_allocated_vram_bytes":torch.cuda.max_memory_allocated(),"peak_reserved_vram_bytes":torch.cuda.max_memory_reserved(),"end_to_end_seconds":time.perf_counter()-started,"gpu_allocation_hours":None,"accounting_owner":"Stage 4D / sacct; runtime is not GPU-hours"})
    (output/"metrics.PRIVATE.json").write_text(json.dumps(metrics,indent=2)+"\n")
    return metrics
