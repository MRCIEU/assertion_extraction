"""Local Qwen loading. Called only after the execution permit is granted."""

from __future__ import annotations


def load_qwen(model_id: str, revision: str, settings: dict):
    """Load one Qwen checkpoint. This round never calls this function."""
    supported = {"temperature", "top_p", "max_new_tokens", "enable_thinking"}
    unknown = sorted(set(settings) - supported)
    if unknown:
        raise ValueError(f"Unsupported generation settings are not replaced: {unknown}")
    if settings.get("enable_thinking") is not False:
        raise ValueError("The study setting requires enable_thinking false.")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision)
    return {"tokenizer": tokenizer, "model": model, "settings": dict(settings)}


def load_prepared_qwen(configuration: dict):
    """Stage 4C adapter to Stage 4B's verified offline loader, after allocation gates.

    The Stage 4B module is intentionally absent at the common base. Missing
    integration fails instead of falling back to the historical online loader.
    """
    from schema_study.extraction.prepared_qwen import load_tokenizer, load_verified_model, validate_configuration

    validate_configuration(configuration)
    if configuration["seed"] != 13:
        raise ValueError("Stage 4C smoke tests require seed 13")
    tokenizer, _ = load_tokenizer(configuration)
    loaded = load_verified_model(configuration)
    model = loaded["model"].to("cuda:0")
    return model, tokenizer
