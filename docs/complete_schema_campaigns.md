# Complete schema campaigns

The next proposed BiomedBERT campaigns comprise E2/P0–P2, or those three
conditions together with E0/P3, E1/P3 and E3/P3. Each condition starts from the
same frozen pretrained model, with an independent seed-13 training trajectory,
ten epochs, the full 11,710-update scheduler horizon and all ten development
assessments. Selection uses positive-predicate development micro-F1 with the
earlier epoch winning a tie. Final development, BioRED test and BC8 evaluation
are required even when the selected epoch was assessed during training.

`schema_study.execution.schema_campaign` produces disabled resource plans and
fail-closed continuation decisions. It does not grant authority, reserve
resources or submit work. The existing formal execution inputs, canonical
ResourceLedger and bounded one-shot dependent handoff remain responsible for
execution. A new granularity-purpose approval is required; the unused native
purpose balance does not authorise these conditions.

## Dependencies and recovery

The condition lifecycle is fresh training, complete epoch development
assessments, selected-checkpoint publication, final evaluations, complete
scientific scoring, integrity validation and terminal accounting. A scheduler
`afterany` dependency may wake a one-shot CPU handoff, but never proves that a
checkpoint is usable. That handoff must first reconcile terminal expenditure,
verify the complete checkpoint inventory and its condition/configuration/data
binding, verify the update boundary and full scheduler horizon, and check for
an existing successor. Only then may it materialise the next execution manifest
from the actual checkpoint and use the original guarded submission path.

Training pauses do not complete a condition. Preserve the exact optimiser,
scheduler, RNG and presentation cursor, and preserve previous and best
checkpoints. Use the existing safe-exit policy with a 900-second initial
publication reserve and advance termination signal. Estimates can be updated
from actual operations without changing scientific populations or training
objectives. Recovery consumes the condition's requested-duration pool; it is
not an extra allocation entitlement. Final evaluation capacity is protected.
If no authorised position is available, retain a durable pending continuation
instead of polling or launching a duplicate.

The five shorter conditions each propose an 18-hour initial training allocation,
a two-hour final evaluation allocation and a two-hour recovery pool. E3/P3
proposes three 18-hour training segments, an eight-hour final evaluation
allocation and a ten-hour recovery pool. Actual successors must be bound after
their dependencies exist; future checkpoint hashes and acceptance receipts must
not be invented. These are planning ceilings, not guaranteed runtimes.

## Schema-specific evaluation acceptance

Native-schema timing and cache evidence cannot be relabelled as evidence for a
different schema. Freeze 32 development candidates for each condition and their
exact encoded windows, token sequences and mention indices. Compare original
FP32 evaluation with schema-and-document caching at window batch size one on
the same RTX 3090 and checkpoint. Require identical discrete entity and
predicate decisions and absolute/relative logit tolerances of 1e-5. Compare at
the first completed epoch and selected final checkpoint, unless those are the
same checkpoint, in which case reuse the accepted evidence. At most 128 paired
presentations are planned per condition. These are computational validation
records, not additional scientific predictions or training updates.

The existing paired efficiency implementation supplies the numerical comparison
and receipt format. Each new receipt must retain the actual condition,
configuration, checkpoint and numerical environment identities before it can be
used by `accepted_evaluation_reuse`. Until it exists, the reference evaluation
path remains authoritative. Failure does not change labels or thresholds; if
the remaining budget cannot support reference evaluation, preserve the
checkpoint and request a cost decision. No broad hardware benchmark or window
batch-size search is part of this campaign.

E3/P3 retains complete 512-token windows with overlap 64. Its higher logical
context and window count require a technical runtime-capacity binding and
actual bounded memory evidence. A native logical-length limit must not be
silently reused. The first real update provides this capacity evidence; no
additional training update is introduced merely for validation.

## Scientific result collection

`schema_study.extraction_evaluation.result_collection.collect_results` wraps the
existing formal evaluator. It rejects incomplete, duplicated or mismatched
populations, while retaining invalid scientific outputs as unavailable. It
adds training support, predicted counts, strict per-predicate counts,
relation-existence confusion, entity confusion, multilabel-set confusion and
conditional predicate discrimination. Entity support counts argument-category
occurrences, two per candidate, rather than unique entities. Predicate support
counts positive candidate-label occurrences. Unsupported labels and supported
but never-predicted labels remain distinct.

The conditional analysis includes only reference-positive, valid
predicted-positive candidates and reports the excluded denominator. It never
replaces fixed-population precision or recall. Common-level projections retain
the same invalid-output and coverage policy and are labelled as projections,
not separately executed schema conditions. All prediction rows and private
reports remain in approved research storage.
