# Supervised extraction across two granularity axes

## Question and current evidence

Does predicting a coarser predicate vocabulary improve detection even when both models are scored at that same coarse level? In the accepted BiomedBERT analysis, training at P0 improved common-P0 positive-predicate micro-F1 over projection from P3 by 6.13 percentage points on BioRED test and 9.79 on BC8. These contrasts concern independently fitted models. They do not estimate the change produced solely by relabelling one model's outputs. The three QLoRA fits will test whether the pattern recurs in a generative extractor. A second comparison holds P3 fixed and examines BiomedBERT entity granularity. No new model effect can be inferred from preflight evidence.

## Frozen scope

| Priority | New fit | Central GPU hours | Training slots (h) | Evaluation slots (h) | Maximum hours |
|---:|---|---:|---|---|---:|
| 1 | Qwen3-8B QLoRA E2/P0 | 42.30 | 14 | 21 + 21 | 56 |
| 2 | BiomedBERT E0/P3 | 19.45 | 12 + 12 | 2 | 26 |
| 3 | BiomedBERT E1/P3 | 20.49 | 13 + 13 | 2 | 28 |
| 4 | Qwen3-8B QLoRA E2/P1 | 43.14 | 14 | 21 + 21 | 56 |
| 5 | Qwen3-8B QLoRA E2/P2 | 43.69 | 14 | 21 + 21 | 56 |
| 6 | BiomedBERT E3/P3, conditional | 45.39 | 21 × 4 | 2 | 86 |
| | Total | 214.46 | 11 slots | 9 slots | 308 |

The baseline registry contains six accepted conditions in the 72-condition design and 27-condition main axes. Retain E2/P3 for each approach and all four accepted BiomedBERT predicate levels. Fit each new condition independently from the frozen base. There are 15 logical units. Repeated training slots share one trajectory and one cumulative limit. Submit only a necessary next slot. A completed fit skips unused slots.

Each fit uses the same 18,725 training candidates, seed 13, microbatch one and accumulation over 16 presentations with the original final partial group. Qwen uses NF4, rank 16, alpha 32, dropout 0.05, learning rate 0.0001 and one 1,171-update epoch with final adapter selection. BiomedBERT uses learning rate 0.00002 and ten epochs over 11,710 updates. Select by development positive-predicate micro-F1, keeping the earlier epoch on ties. Preserve the original schema, text, targets, loss, input order, thresholds and inference settings. The supervised populations comprise 6,007 development, 6,275 BioRED test and 26,590 BC8 candidates. The two disjoint Qwen partitions contain 19,523 and 19,349 candidates. Keep invalid generations in the denominator.

## Evidence and release boundaries

The dedicated verify module reads the frozen registry, canonical condition matrix, accepted supervised manifests, candidate database and asset receipts on a CPU node. It checks content hashes, order and partition coverage, existing hardware records and the three 32-candidate panels. The campaign module checks ancestry, work-unit binding, scheduler arguments, the canonical ledger and lock evidence. It emits private disabled proposals only. Test-only command rendering never contacts Slurm for GPU scheduling. Neither module issues approvals, reservations or jobs. The original shared runner remains the sole release path.

The first five training configurations have matching hardware evidence. E3 raises the maximum complete input from 1,646 to 3,974 tokens. Verify the independent audit's baseline, condition, configuration hashes, untruncated text and markers, window implementation and concerns. Require separate matching hardware evidence for training and evaluation. An E5 run cannot clear this gate. If necessary, seek separate permission for one isolated RTX 3090 allocation up to 1,200 seconds to test a complete longest-input update, strict state restoration and paired FP32 evaluation on the 32 frozen development cases. Do not promote that update.

At the first BiomedBERT development assessment and again at the selected checkpoint, validate the paired reference and cache on the new condition's panel. Require identical discrete decisions and absolute and relative logit tolerances of 0.00001. Use exact pretokenisation and fixed-checkpoint evaluation reuse only under the accepted protocol. Never cache trainable representations.

For Qwen, the existing exported-model path requires an exact final acceptance reference including fresh-process readback. The integrated slot checker accepts this field only for the selected supervised Qwen export. It revalidates the training receipt, exact export and independent readback. The adjacent patch is historical evidence and must not be applied again. The E2/P3 batch-two receipt is adapter-specific. Require matching evidence before applying that override. The original unmodified reference path remains available subject to feasibility. After reserving 900 seconds per slot, the tighter partition permits at most 3.83 seconds per candidate including startup. A short earlier native reference panel suggests a risk of exceeding this limit. Do not assume transfer of throughput or expand the envelope.

## Activation and settlement

Require a dated institutional and researcher confirmation, the existing project ID and ledger, an approved project amendment with previous and new project digests, a bound resource envelope and a bounded research-purpose grant. Revalidate the ledger snapshot, all prior envelopes, site and profile hashes, source commit, sample, slots, workload identities, condition and unit ceilings, activation and expiry. A renewal changing expiry requires a quiescent ledger under the existing procedure. Preserve the existing 750,000-second budget and propose adding 1,108,800 seconds to reach 1,858,800. Limit both cumulative requested duration and actual campaign expenditure to 1,108,800 seconds. The latter includes outstanding commitments when testing capacity. Early completion releases unused reservation time without restoring requested-duration allowance.

Limit the campaign to three workers, 79,200 seconds per allocation, 237,600 outstanding seconds and 120 days from activation. Respect the tighter live global or institutional limits. The initial three slots would reserve 140,400 seconds in total if eligible. Each uses one RTX 3090 with at least 23,000 MiB accessible memory, four CPUs, 32 GiB host memory, one node and one task. Do not reserve a future slot speculatively.

Before each release, inspect accepted outputs, predecessor, ordered cursor, existing queue and terminal jobs. Verify the immutable release and check remaining time to expiry. Use the shared lock-protected reservation transaction, bind manifest and scheduler identity, and retain the reservation for any ambiguous scheduler response until reconciled. No automatic retry or requeue. Settle each terminal allocation from allocation-level accounting, including failures. A clean pause needs an accepted complete update, matching state and exact parent. Restore model, optimizer, scheduler, random state and cursor without resetting the schedule. A failed execution or exhausted slot count requires review.

## Handling a partial encoder evaluation

A successful allocation can end at a request boundary. After settlement, verify the selected checkpoint and derive the ordered example IDs from the frozen split. Use `formal_axis_extension.evaluation_progress.encoder_split_review` before scoring a sequential encoder split. It verifies the receipt, snapshot, database and the exact completed prefix. A missing or contradictory receipt, a changed binding or a prediction gap requires investigation. Keep the returned inventory private.

Record a verified pause independently of the other conditions. Retain every completed split and the paused split's original snapshot. A remaining suffix has no execution authority of its own. Check the original attempt and requested-duration limits before planning any additional allocation. Require complete, unique coverage and the standard scientific checks before reporting a condition as accepted.

## Analysis after scientific acceptance

The acceptance helpers operate on already verified receipts and settled records. Require complete trajectories, checkpoint lineage, full split identity and one terminal prediction per candidate. Preserve raw responses and statuses privately. Keep condition-specific evidence outside the shared registry pending audited integration. Distinguish prepared, awaiting authority, submitted, running, normally paused, training complete, evaluation complete, scientifically accepted and failed or blocked states.

Use unrounded counts by corpus. Report native and common-space entity typing, positive predicate and strict joint precision, recall and F1, detection, invalid predictions and per-category support. Separate projection of fixed predictions from an independent fit contrast in the same space. Preserve linked reference cases detected by both, only the coarse model, only the fine model or neither. Resample documents jointly across models using the existing paired implementation (2,000 replicates, seed 13). Compare within-approach differences and their paired difference across approaches. Intervals are conditional on fitted models and cannot quantify training-seed variability or isolate causal architectural effects.

For the entity axis, report category support, residual and evaluation-only labels, input lengths and actual GPU costs. Treat single-category E0 typing as structurally uninformative. Interpret changes in predicate performance separately from increased entity typing difficulty and input length.
