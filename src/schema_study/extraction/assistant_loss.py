"""Exact assistant-only causal CE without prompt-position vocabulary logits."""


def assistant_position_loss(model, batch, observer=None):
    import torch
    import torch.nn.functional as F

    labels = batch["labels"]
    if labels.ndim != 2 or labels.shape != batch["input_ids"].shape:
        raise ValueError("Invalid assistant labels")
    supervised = labels[:, 1:] != -100
    if not bool(supervised.any(dim=1).all()):
        raise ValueError("Every row needs a supervised next-token target")
    # Position j predicts label j+1. Union permits different boundaries/padding
    # without changing the original global mean over non-ignored target tokens.
    positions = torch.nonzero(supervised.any(dim=0), as_tuple=False).flatten()
    targets = labels[:, positions + 1]
    output = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                   use_cache=False, logits_to_keep=positions)
    logits = output.logits
    if logits.shape[:2] != targets.shape:
        raise ValueError("Backend did not honour selected causal logit positions")
    if observer is not None:
        observer({'sequence_tokens':labels.shape[1], 'selected_positions':positions.numel(),
                  'supervised_tokens':int(supervised.sum()),'logits_shape':list(logits.shape),
                  'next_token_shift':1,'dense_logits_fallback':False})
    return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                           targets.reshape(-1), ignore_index=-100)
