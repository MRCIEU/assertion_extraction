# Integrated study guide

The maintained design crosses six entity levels with four predicate levels and three extraction approaches. The [accepted configuration](accepted_study_configuration.md) defines the population and training objectives. Interpretation starts with the native reference E2/P3 and the intersecting axes. The archived enumerators for earlier studies do not define this matrix.

## From inputs to estimates

| Research step | Maintained implementation under `src/schema_study` | Check |
|---|---|---|
| Freeze the candidate population | `design/study_package.py`, `design/joint_contract.py` | Compare ordered keys, document membership, marked arguments and input hashes. Gold targets are separate from messages. |
| Bind independent fits | `formal_axis_extension/verify.py`, `extraction/joint_extraction.py` | Seed 13, independent initialisation, full scheduler horizon, exact cursor and optimiser state. |
| Verify scientific inputs and release | `execution/axis_submission.py`, `execution/experiment_governance.py` | Verify the selected checkpoint and actual files. Exported adapters require matching completion and independent readback evidence. |
| Handle finite events | `formal_axis_extension/events.py`, `execution/resource_ledger.py` | A recorded submission intent precludes another submission. The ledger authorises every allocation. A stop marker prevents subsequent releases. |
| Score complete populations | `extraction_evaluation/result_collection.py`, `formal_axis_extension/acceptance.py` | Check unique identities across all splits, invalid outcomes, full prediction coverage, selected epoch and settled execution records. |
| Analyse paired populations | `granularity_analysis/metrics.py`, `groups.py`, `plots.py`, `publish.py` | Compare common target spaces after set projection. Resample documents within each corpus. |
| Assess source evidence | `source_grounded/correspondence.py`, `source_grounded/evidence.py`, `semantics/semantic_runtime.py` | Keep quotations, referents, qualifiers and atom boundaries separate. A verified offset does not certify the interpretation. |
| Compare resource scenarios | `resource_optimisation/simulate.py` | Offline scenarios depend on duration and capacity assumptions. They do not reserve hardware. |

BiomedBERT selects the earliest maximum development positive-predicate micro-F1 across ten epochs. The generative model uses the final checkpoint after one epoch. Training completion alone does not establish a complete evaluation. Accepted development, test and external populations contain 6,007, 6,275 and 26,590 candidates respectively. Binary detection pools all positive predicates. Predicate micro-F1 counts individual positive labels after deduplication. Exact set accuracy counts candidates. A strict positive assertion also requires both argument types. E0 supplies only one entity category, so perfect E0 typing offers no evidence of category discrimination.

An absent reference edge denotes an annotated negative within the eligible population. An invalid output is recorded separately. Source information coverage assigns zero to a verified missed extraction only when the relevant denominator is known. Unavailable evidence remains missing. Report conditional semantic results separately from coverage and disclose the sampling design, including inverse inclusion weights for the external source sample.

## Offline checks

Use a prepared Python environment with the study dependencies. From the repository root, run the following checks on synthetic fixtures.

```sh
export PYTHONPATH=src:tests:tests/formal_axis_extension
python -m unittest test_events test_handoff test_six_conditions test_export_receipt test_resource_phases
python -m schema_study.cli --help
python -m pip wheel --no-index --no-deps --no-build-isolation --wheel-dir /tmp/schema-wheels .
```

The tests exercise receipt validation, repeated events, ledger recovery and scoring. The full suite also uses optional numerical libraries and archived fixtures. The package metadata and historical environment definitions are not substitutes for the exact runtime manifest of an accepted experiment. Corpus reproduction requires authorised access to frozen inputs, predictions and receipts. Keep external operator scripts and execution manifests private.

## Integration history

| Source | Treatment |
|---|---|
| Formal evaluation base `d3ec849` and extension `069d366` | Preserve as execution anchors. Apply receipt corrections separately. |
| Granularity analysis `0525d3d` | Incorporate paired analyses, structural checks and report generation. |
| Semantic validation `e9a1fd6` | Incorporate forensic replay, diagnostic controls and sampling checks. |
| Resource analysis | Incorporate offline simulation and its tests. Keep site acquisition and scheduling proposals separate. |
| Earlier review, planning and repair branches | Preserve provenance and compatibility redirects. Consider archival only after checking external dependencies. |

See the [module map](repository_organisation.md) and [compatibility map](module_compatibility.json) for historical paths. The integration branch is for review. Its use does not change the repository default branch.

## Technical validation and interpretation

The manual CI workflow uses standard-library synthetic fixtures, a command-line help check and shell syntax validation. It has no automatic push trigger. The full numerical suite requires an isolated research environment. Neither suite replaces acceptance of an actual allocation.

The technical validation entry point is `execution/efficiency_validation.py`. The axis contract in `execution/axis_compatibility.py` limits each independently fitted adapter to the same 16 development candidates under original, pretokenised and paired decoding. The small panel can reject a mode through disagreement. It cannot prove universal equivalence. Budget screening includes startup, the whole measured pass, input-length variation, generation tails and publication. The original inference path remains subject to capacity checks.

The E3 hardware check separates an unlabelled longest-input capacity probe from one isolated training update using training examples only. Compare full checkpoint state after restoration. Compare original and cached FP32 predictions on the fixed development panel. Preserve separate evidence for the first development assessment and model selection. Never promote a validation checkpoint.

`granularity_analysis/sentence_strata.py` groups matched outcomes by the minimum sentence gap between annotated mentions. Keep missing gaps separate, retain the complete negative population for false-positive rates and weight the source sample only for its intended positive-reference estimand. Relation detection alone does not measure fidelity. The break-even calculation assumes equal source mass per reference and valid observations throughout. It provides a sensitivity scenario only.
