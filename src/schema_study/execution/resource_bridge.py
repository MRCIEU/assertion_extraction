"""Narrow Stage 4D binding for Stage 4C's future integrate(plan, refs)."""
from schema_study.execution.resource_contract import require


class ResourceRuntimeBinding:
    """Compose with A's task and B's asset bindings; never constructs a model.

    The accounting client must query the entire ledger history for the current
    user, not just this job. Missing records remain blocking reservations.
    """
    def __init__(self, ledger, execution_id, accounting, *, since, user):
        self.ledger = ledger
        self.execution_id = execution_id
        self.accounting = accounting
        self.since = since
        self.user = user

    def claim_existing_reservation(self, manifest_sha256, job_id):
        snapshot = self.accounting.snapshot(since=self.ledger.accounting_since(), user=self.user)
        return self.ledger.claim_existing_reservation(self.execution_id, manifest_sha256, job_id, snapshot)


def scheduler_manifest_fields(proposal, reservation_token, approval):
    """Overlay on C's verified disabled template, then run C's full validation.

    CPU/memory/GRES/QOS/environment/manifest file references still come from C/B;
    this function cannot produce a runnable allocation on its own.
    """
    require(proposal["scheduler"] == approval["scheduler"], "Wrong scheduler scope")
    return {"executable": False, "execution_id": proposal["execution_id"], "reservation_id": reservation_token,
            "repository_commit": proposal["identity"]["repository_commit"], "resource_identity": proposal["identity"],
            "expires_at": approval["valid_until"], "output_dir": proposal["output_destination"],
            "limits": {"max_requests": proposal["requests"], "max_examples": proposal["training_examples"],
                       "max_steps": proposal["training_steps"], "max_total_input_tokens": proposal["input_tokens"] + (proposal["target_tokens"] if proposal["training_examples"] else 0),
                       "max_total_output_tokens": proposal["output_tokens"], "max_sequence_tokens": proposal["max_sequence_tokens"],
                       "max_new_tokens": proposal["max_output_tokens_per_request"]}}

# Frozen callers retain these names; the implementation is shared.
stage4c_fields = scheduler_manifest_fields
