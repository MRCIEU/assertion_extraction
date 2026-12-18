# Paired semantic pilot

## Estimands and design

Freeze a single reference-positive panel and retain its order. Sample strata are balanced within corpus by detection in two accepted predicate conditions. The entity contrast uses accepted predictions on the same candidates but derives its own detection strata. All results are descriptive within the panel. No population weights, accuracy claims or extrapolation to false positives are justified.

The unit is a distinct self-contained scientific statement with its essential restrictions. A source-only pass sees indexed title and abstract sentences with verified mention markers. No reference relations, extraction outcomes, judge expectations or condition metadata enter this pass. Reconstruct exact quotations and offsets from the original document. Preserve unresolved inventories in full. A partially valid list cannot supply a smaller denominator. Scope, literal aliases, direction, negation and qualification checks are conservative screens. They cannot establish attribution, paraphrase fidelity, true exhaustiveness or biomedical validity. Preserve the original per-sentence certainty observations and truncation flags without averaging into a relationship score.

[Dušek and Kasner (2020)](https://aclanthology.org/2020.inlg-1.19/) motivate separate entailment directions. [Dejl et al. (2026)](https://aclanthology.org/2026.findings-acl.1744/) motivate judging coverage of individual facts. Here the inventory is fixed independently of predictions. Support uses masked original evidence as premise for each assertion proposition. Separate relations from informative type claims. Reverse coverage uses the assertion alone as premise and requires every essential qualifier of a unit. Missing information is insufficient for contradiction. E0 and operational residuals receive no entity credit.

For positive assertions report supported propositions over eligible propositions and keep all three labels and unassessable counts. Report mean and pooled strict coverage on assessable positives, zero coverage and missingness. For overall coverage use all known inventories, including genuine misses with zero retained units. Report bounds from confirmed units to confirmed plus unresolved units divided by all known units. Report unknown inventories separately. Compare counts and paired difference bounds by detection stratum within corpus. Contrast variation by inventory size as a sensitivity check without recombining statements or changing the primary denominator. A small seeded review sheet and its separate answer key become available only after pilot analysis.

## Offline preparation

Use scheduled CPU allocations with a private output directory, offline model assets and a clean checkout. Set PYTHONPATH to src and scripts/semantic_evaluation. These commands do not submit work.

```sh
python -B scripts/semantic_evaluation/prepare_statements.py --previous "$PREVIOUS" --formal "$FORMAL" --out "$FROZEN"
python -B scripts/semantic_evaluation/verify_statement_panel.py --folder "$FROZEN" --previous "$PREVIOUS" --registry "$REGISTRY" --predicate_root "$PREDICATE" --output "$CROSS"
python -B scripts/semantic_evaluation/statement_package.py pack --folder "$FROZEN" --cross "$CROSS" --output "$REQUEST" --expiry "$DEADLINE"
python -B scripts/semantic_evaluation/statement_package.py verify --package "$REQUEST/REQUEST.PRIVATE.json"
```

Use the original package and its independently recorded digest for recovery. Rebuilding is unnecessary. Verification checks source identity and transitive input files. It never changes permissions or authorises execution.

## Central execution interface

The only permitted owner is the existing central project service. A disabled package is an import request. No launch command or competing controller is provided. Use a clean, reviewed source revision and the existing claimed allocation path. Keep all inputs and outputs private. Stage ceilings include startup and termination. Use the shorter of the parent permissions, the package deadline and 30 days from effective approval.

| Stage | Maximum requests | Output tokens each | Maximum GPU seconds | Evidence needed |
| --- | ---: | ---: | ---: | --- |
| diagnostics | 48 | 32 | 600 | Frozen diagnostics with key withheld |
| controls_source | 8 | 2048 | 1500 | Exact real inputs |
| controls_judge | 32 | 256 | 1500 | Accepted sealed source and nonempty derivation |
| pilot_source | 48 | 2048 | 6600 | All release checks and feasible design |
| pilot_judge | 192 | 256 | 4200 | Same release and accepted pilot inventory |

Require permission and formal priority checks, canonical proof of spare capacity and scientific deduplication across all stages, intents and receipts. Both requested and actual seconds must fit each phase and the campaign. At most one outstanding allocation including queued work. Never requeue or retry. An unresolved scheduler response blocks resubmission. Check scheduler and accounting independently first. Keep the original raw record and investigate any partial or failed output.

Use paired_semantics.preflight as an additional offline check on verified central facts. The owner must independently establish each fact and enforce the same constraints under its existing transaction and ledger mechanism. For each approved stage derive a **new** complete acceptance from the verified spec. Keep requests, version, stage, population and contexts unchanged. Bind the immutable package reference, previous stage reference for judgements and release reference for the pilot. Bind the exact acceptance file by path and SHA256 in task.source_acceptance and in both approval.semantic_acceptance and workload.semantic_acceptance. Use the approved item list and real dataset/split per request. The task uses semantic-task-v2, the contract for the selected stage, population_id and rows. The existing inference backend keeps greedy, non-thinking BF16 batch one. Never run these requests through a legacy source binding.

The owner supplies a verified settled record with stage, state, job_id, actual and requested seconds, accepted_by_owner, execution_id, manifest reference and accounting state and exit_code. A pilot record also carries the release reference. Process on CPU with statement_package.py process --package FILE --stage STAGE --receipt FILE --output DIRECTORY and supply --previous FILE for judgements. Source processing freezes the inventory before projection and creates exact next inputs, contexts, item hashes and mappings. Empty derivations have no GPU successor. Use the same private directory on recovery. Matching sealed files can be read again and differing bytes stop processing.

Assess with statement_package.py assess --package FILE --evidence FILE --output FILE. Evidence includes bound diagnostics and controls_judge stage receipts, engineering checks and measured timing inputs for source and judge. Freeze all diagnostic outputs before reading expectations. Require 48 valid outputs, at least 29 agreements in 42 fixed judgements, at least eight neutral agreements and fewer than two false causal entailments. Require eight traceable controls, six usable pairs including two of each type, no systematic identity, qualifier or context error, checks for universal zero coverage and conservative allocation feasibility. Release checks are operational safeguards. An empty reference relation set has no legitimate positive control or positive projection. Never replace a case, infer a negative claim, or count the absence of both judgements as success. An infeasible design holds the pilot regardless of scheduler success. A failed diagnostic need not prevent independent controls.

The owner verifies every receipt, including the accounting record, before accepting it. A passed offline check alone never initiates work. Retain all historic failures and keep manual review decisions empty.
