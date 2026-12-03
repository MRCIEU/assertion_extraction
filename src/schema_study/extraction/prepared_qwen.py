"""Offline checkpoint interface and model-free, CPU-only prompt tokenisation."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import tempfile
import time

from schema_study.execution.model_preparation import MODEL_ID, REVISION, digest_json, external_directory, verify_snapshot

# Kept dependency-free; regression tests compare these to learning_conditions.
LORA_TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def execution_configuration(checkpoint: Path, manifest: Path, *, seed: int) -> dict:
    """Build an external execution specification, without importing Torch."""
    config = {"format": "prepared-qwen-v1", "model_id": MODEL_ID, "revision": REVISION,
              "checkpoint_path": str(checkpoint.absolute()), "tokenizer_path": str(checkpoint.absolute()),
              "checkpoint_manifest": str(manifest.absolute()), "precision": "bf16",
              "quantization": "none", "local_files_only": True, "trust_remote_code": False,
              "enable_thinking": False, "seed": seed, "device_validation": "deferred_to_allocation",
              "lora": {"rank": 16, "alpha": 32, "dropout": 0.05,
                       "target_modules": list(LORA_TARGET_MODULES), "learning_rate": 1e-4}}
    validate_configuration(config)
    return config


def validate_configuration(config: dict) -> None:
    required = {"format": "prepared-qwen-v1", "model_id": MODEL_ID, "revision": REVISION,
                "precision": "bf16", "quantization": "none", "local_files_only": True,
                "trust_remote_code": False, "enable_thinking": False}
    if any(type(config.get(k)) is not type(v) or config.get(k) != v for k, v in required.items()):
        raise ValueError("Execution specification differs from the approved offline protocol")
    if type(config.get("seed")) is not int or config["seed"] < 0:
        raise ValueError("Exactly one explicit nonnegative integer seed is required")
    for key in ("checkpoint_path", "tokenizer_path", "checkpoint_manifest"):
        if not Path(config[key]).is_absolute():
            raise ValueError("Execution paths must be explicit and absolute")
    if config["tokenizer_path"] != config["checkpoint_path"]:
        raise ValueError("Tokenizer and checkpoint must use the same snapshot")
    expected = {"rank": 16, "alpha": 32, "dropout": 0.05,
                "target_modules": list(LORA_TARGET_MODULES), "learning_rate": 1e-4}
    if config.get("lora") != expected:
        raise ValueError("LoRA configuration differs from the repository protocol")


def offline_environment() -> None:
    """Make the entire current process offline before importing HF libraries."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


def verified_identity(config: dict, *, tokenizer_only: bool) -> dict:
    validate_configuration(config)
    manifest = json.loads(Path(config["checkpoint_manifest"]).read_text())
    if manifest.get("status") != "verified":
        raise ValueError("A completed, verified checkpoint receipt is required")
    rows = verify_snapshot(manifest, Path(config["checkpoint_path"]), tokenizer_only=tokenizer_only)
    return {"model_id": MODEL_ID, "revision": REVISION, "manifest_sha256": digest_json(manifest),
            "verified_files": {r["name"]: r["sha256"] for r in rows}}


def load_tokenizer(config: dict):
    identity = verified_identity(config, tokenizer_only=True)
    offline_environment()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(config["tokenizer_path"], revision=REVISION,
        local_files_only=True, trust_remote_code=False, use_fast=True)
    identity["transformers_version"] = importlib.metadata.version("transformers")
    identity["tokenizers_version"] = importlib.metadata.version("tokenizers")
    identity["chat_template_sha256"] = hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()
    return tokenizer, identity


def load_verified_model(config: dict):
    """FUTURE execution only: caller owns allocation and GPU/BF16 validation.

    Stage 4B never calls this function. No device map, quantisation or remote
    code can be supplied through this interface. All files are re-hashed first.
    """
    verify_started = time.perf_counter()
    identity = verified_identity(config, tokenizer_only=False)
    verify_seconds = time.perf_counter()-verify_started
    offline_environment()
    import torch
    from transformers import AutoModelForCausalLM
    load_started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(config["checkpoint_path"], revision=REVISION,
        local_files_only=True, trust_remote_code=False, torch_dtype=torch.bfloat16,
        use_safetensors=True, device_map=None, attn_implementation="sdpa")
    return {"model": model, "identity": identity, "configuration": dict(config),
            "timing":{"checkpoint_verification_seconds":verify_seconds,
                      "from_pretrained_seconds":time.perf_counter()-load_started}}


def validate_messages(messages: list[dict]) -> None:
    if not isinstance(messages, list) or not messages:
        raise ValueError("Messages must be a nonempty list")
    roles = []
    for message in messages:
        if set(message) != {"role", "content"} or not isinstance(message["content"], str):
            raise ValueError("Only explicit text role/content messages are supported")
        roles.append(message["role"])
    if roles not in (["user"], ["system", "user"]):
        raise ValueError("This interface supports zero-shot messages only")


def render_tokens(tokenizer, messages: list[dict], assistant: str | None = None) -> dict:
    """Exact non-thinking template; no truncation, padding or neural forward pass.

    The returned training row matches production_lora.collate_rows. A failed
    prefix alignment is an error, never a guessed assistant-loss boundary.
    """
    validate_messages(messages)
    kwargs = {"add_generation_prompt": True, "enable_thinking": False}
    text = tokenizer.apply_chat_template(messages, tokenize=False, **kwargs)
    ids = tokenizer.apply_chat_template(messages, tokenize=True, **kwargs)
    if ids != tokenizer.encode(text, add_special_tokens=False):
        raise ValueError("Rendered text and chat-template tokenisation disagree")
    result = {"rendered_prompt": text, "prompt_tokens": len(ids), "input_ids": list(ids),
              "pad_id": tokenizer.pad_token_id, "eos_id": tokenizer.eos_token_id,
              "enable_thinking": False, "boundary": "exact_prefix"}
    if assistant is not None:
        if not isinstance(assistant, str) or not assistant:
            raise ValueError("Assistant target must be a nonempty string")
        complete = tokenizer.apply_chat_template(messages + [{"role": "assistant", "content": assistant}],
            tokenize=True, add_generation_prompt=False, enable_thinking=False)
        if complete[:len(ids)] != ids or len(complete) <= len(ids):
            raise ValueError("Assistant supervision cannot be aligned to the generation prefix")
        if tokenizer.eos_token_id not in complete[len(ids):]:
            raise ValueError("Completed assistant template has no EOS token")
        result.update(input_ids=list(complete), target_tokens=len(complete)-len(ids))
    return result


def validate_tokenizer(tokenizer) -> dict:
    messages = [{"role": "system", "content": "Synthetic fixture. Reply briefly."},
                {"role": "user", "content": "Synthetic example: alpha and beta. 中文。"}]
    a = render_tokens(tokenizer, messages, "synthetic answer")
    b = render_tokens(tokenizer, messages, "synthetic answer")
    if a != b:
        raise ValueError("Tokenisation is not reproducible")
    suffix = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    if not a["rendered_prompt"].endswith(suffix):
        raise ValueError("Unexpected non-thinking assistant generation prefix")
    expected = {"<|endoftext|>": 151643, "<|im_start|>": 151644, "<|im_end|>": 151645,
                "<think>": 151667, "</think>": 151668}
    actual = {s: tokenizer.convert_tokens_to_ids(s) for s in expected}
    if actual != expected or tokenizer.eos_token_id != 151645 or tokenizer.pad_token_id != 151643:
        raise ValueError("Special tokens differ from the expected Qwen3 protocol")
    return {"synthetic": True, "status": "passed", "special_tokens": actual,
            "assistant_prefix": suffix, "eos_id": tokenizer.eos_token_id, "pad_id": tokenizer.pad_token_id,
            "prompt_tokens": a["prompt_tokens"], "target_tokens": a["target_tokens"],
            "reproducible": True, "neural_model_loaded": False}


def count_manifest(tokenizer, source: Path, output: Path, identity: dict) -> dict:
    """Consume an explicit adapter JSONL, never interpret a scientific schema.

    Row: {request_id, messages, assistant?}. Output contains counts and opaque
    request IDs, hence both input and output belong in approved research storage.
    """
    totals = {"records": 0, "prompt_tokens": 0, "target_tokens": 0, "max_total_tokens": 0}
    with source.open() as records, atomic_output(output) as destination:
        seen = set()
        for line in records:
            row = json.loads(line)
            if set(row) - {"request_id", "messages", "assistant"}:
                raise ValueError("Unrecognised prompt adapter fields")
            key = row["request_id"]
            if not isinstance(key, str) or not key or key in seen:
                raise ValueError("Request IDs must be nonempty unique strings")
            seen.add(key)
            result = render_tokens(tokenizer, row["messages"], row.get("assistant"))
            counts = {"request_id": key, "prompt_tokens": result["prompt_tokens"],
                      "target_tokens": result.get("target_tokens", 0), "total_tokens": len(result["input_ids"])}
            destination.write(json.dumps(counts) + "\n")
            totals["records"] += 1
            totals["prompt_tokens"] += counts["prompt_tokens"]
            totals["target_tokens"] += counts["target_tokens"]
            totals["max_total_tokens"] = max(totals["max_total_tokens"], counts["total_tokens"])
    return {"status": "complete", "identity": identity, "totals": totals, "truncation": False}


@contextlib.contextmanager
def atomic_output(path: Path):
    """Publish only completed outputs, without overwriting earlier work."""
    external_directory(path.parent)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".pending-count-", delete=False) as stream:
            temporary = Path(stream.name)
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configuration", type=Path)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("validate-tokenizer")
    check.add_argument("output", type=Path)
    count = sub.add_parser("count")
    count.add_argument("input", type=Path)
    count.add_argument("output", type=Path)
    count.add_argument("summary", type=Path)
    args = parser.parse_args()
    destination = args.output if args.command == "validate-tokenizer" else args.summary
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    tokenizer, identity = load_tokenizer(json.loads(args.configuration.read_text()))
    if args.command == "validate-tokenizer":
        report = {**validate_tokenizer(tokenizer), "identity": identity}
        destination = args.output
    else:
        report = count_manifest(tokenizer, args.input, args.output, identity)
        destination = args.summary
    with atomic_output(destination) as stream:
        json.dump(report, stream, indent=2)


if __name__ == "__main__":
    main()
