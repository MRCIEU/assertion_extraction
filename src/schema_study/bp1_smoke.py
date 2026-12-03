"""Bounded single-GPU measurements; imported neural libraries only after gates.

This module reuses production generation, masking and LoRA optimisation. It
does not submit jobs, retry requests, choose schemas or allocate a budget.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from schema_study.bp1_execution import require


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

    limits = plan["limits"]
    training = plan["mode"].startswith("lora")
    expected_tokens = check_population(plan["mode"], rows, limits)
    torch.manual_seed(13)
    torch.cuda.manual_seed_all(13)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    model, tokenizer = bindings.load_assets(training=training)
    torch.cuda.synchronize()
    loaded = time.perf_counter()
    metrics = {"empirical": True, "model_load_seconds": loaded-started, "seed": 13, "maximum_supported_sequence_length": None, "maximum_supported_micro_batch": None, "capacity_claim": "Only the fixed tested setting can be established; no search performed."}
    if not training:
        from schema_study.production_inference import transformers_generate

        # Retokenise with the verified tokenizer before the first request.
        for row in rows:
            require(len(tokenizer.encode(row["prompt"], add_special_tokens=False)) == row["input_tokens"], "Stage 4A/B token count mismatch")
        ledger = output/"predictions.PRIVATE.jsonl"
        valid_format = valid_category = input_tokens = output_tokens = 0
        batches = []
        model.eval()
        with ledger.open("x") as handle:
            for start in range(0, len(rows), limits["micro_batch_size"]):
                batch = rows[start:start+limits["micro_batch_size"]]
                torch.cuda.synchronize()
                begin = time.perf_counter()
                results = transformers_generate(model, tokenizer, [r["prompt"] for r in batch], limits["max_new_tokens"], 0.0, 1)
                torch.cuda.synchronize()
                batches.append({"requests":len(batch),"seconds":time.perf_counter()-begin,"capacity":limits["micro_batch_size"]})
                require(len(results) == len(batch), "Backend omitted requests")
                for row, result in zip(batch, results):
                    require(result["completion_tokens"] <= limits["max_new_tokens"], "Output bound exceeded")
                    complete = result.get("finish_reason") == "eos"
                    parsed = bindings.classify_output(row, result["raw"], complete=complete)
                    require(type(parsed.get("format_valid")) is bool and type(parsed.get("category_valid")) is bool, "Stage 4A validity interface missing")
                    valid_format += parsed["format_valid"]
                    valid_category += parsed["category_valid"]
                    input_tokens += result["prompt_tokens"]
                    output_tokens += result["completion_tokens"]
                    handle.write(json.dumps({**bindings.prediction_metadata(row), **result, "validation":parsed, "status":parsed["status"], "prediction":parsed["prediction"], "execution_status":"completed", "output_complete":complete})+"\n")
                    handle.flush()
        elapsed = sum(b["seconds"] for b in batches)
        metrics.update({"requests":len(rows),"input_tokens":input_tokens,"output_tokens":output_tokens,"generation_seconds":elapsed,"requests_per_second":len(rows)/elapsed,"output_tokens_per_generation_second":output_tokens/elapsed,"format_valid_rate":valid_format/len(rows),"valid_category_prediction_rate":valid_category/len(rows),"batches":batches,"batch_slot_utilisation":len(rows)/(len(batches)*limits["micro_batch_size"]),"prefill_tokens_per_second":None,"decoding_tokens_per_second":None,"prefix_caching":{"status":"not_supported_by_this_transformers_path","measured":False}})
    else:
        from schema_study.production_lora import collate_rows, fit, production_configuration, restore_into_new_model
        from schema_study.assistant_loss import assistant_position_loss
        # Reuse production prompt/padding masking, rather than a second collator.
        batches = [collate_rows(rows[i:i+limits["micro_batch_size"]]) for i in range(0,len(rows),limits["micro_batch_size"])]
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
        times = []
        result = fit(model,batches,configuration=configuration,steps=limits["max_steps"],output_dir=output/"checkpoint",fingerprints={"input":plan["manifests"]["task"]["sha256"],"configuration":plan["execution_id"]},step_observer=times.append,loss_function=assistant_position_loss)
        # fit already validates writing and reading a finite adapter checkpoint.
        # Restore into the existing base without taking another optimiser step.
        saved = torch.load(output/"checkpoint"/"adapter_checkpoint.pt",map_location="cpu",weights_only=False)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4)
        restored, _ = restore_into_new_model(saved,model,optimizer,expected={"input":plan["manifests"]["task"]["sha256"],"configuration":plan["execution_id"],"total_steps":limits["max_steps"]},load_optimizer=True)
        require(restored == result["steps"], "Checkpoint restore step mismatch")
        actual_presentations = result["steps"]*16
        actual_tokens = sum(len(rows[i % len(rows)]["input_ids"]) for i in range(actual_presentations))
        elapsed = sum(times)
        metrics.update({"optimiser_steps":result["steps"],"optimiser_step_seconds":times,"gradient_accumulation":result["accumulation"],"assistant_mask_verified":True,"checkpoint_written_and_state_reloaded":True,"fresh_process_reload_measured":False,"training_presentations":actual_presentations,"training_tokens":actual_tokens,"training_tokens_per_second":actual_tokens/elapsed if elapsed else None,"tested_sequence_length":max(len(r["input_ids"]) for r in rows),"tested_micro_batch":limits["micro_batch_size"],"planned_training_token_ceiling":expected_tokens})
    torch.cuda.synchronize()
    metrics.update({"peak_allocated_vram_bytes":torch.cuda.max_memory_allocated(),"peak_reserved_vram_bytes":torch.cuda.max_memory_reserved(),"end_to_end_seconds":time.perf_counter()-started,"gpu_allocation_hours":None,"accounting_owner":"Stage 4D / sacct; runtime is not GPU-hours"})
    (output/"metrics.PRIVATE.json").write_text(json.dumps(metrics,indent=2)+"\n")
    return metrics
