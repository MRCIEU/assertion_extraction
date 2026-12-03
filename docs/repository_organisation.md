# Scientific responsibilities and compatibility

The maintained package is organised by research responsibility. Implementations have been moved, not copied. The original flat modules redirect to the same Python module objects, preserving old imports, private helper access, monkeypatch behaviour and class lookup during checkpoint deserialisation. The machine-readable [compatibility map](module_compatibility.json) lists every relocation. A new source layout has a new source identity; it does not rewrite any frozen data, schema, protocol, model, checkpoint or execution manifest.

| Package | Responsibility and principal interface |
| --- | --- |
| `datasets` | BioRED/BC8 source records, candidate correspondence and accepted input preparation |
| `representation` | Entity hierarchies, predicate projections, category definitions and structural diagnostics |
| `models` | Joint BiomedBERT encoder; historical model helpers remain identified by their older contracts |
| `design` | `study_package` builds the frozen shared population and 72-condition matrix |
| `extraction` | `joint_extraction` implements NF4 zero-shot, condition-specific QLoRA and full encoder fine-tuning; token, loss and accepted inference helpers are shared |
| `extraction_evaluation` | `joint_scoring` accounts for valid, invalid, missing and failed predictions and native/common-level scores |
| `semantics` | Source-linked support/completeness interfaces, linguistic certainty, restricted comparisons and review |
| `analysis` | `condition_comparisons` provides the current paired statistics and reporting; superseded two-setting contracts are in `legacy` |
| `execution` | Governed runtime, model/encoder validation, profiling acceptance, experiment waves and the single ResourceLedger protocol |
| `preservation` | Checkpoint publication/read locks, restoration roles, prediction packing and storage preflight |
| `legacy` | Reproduction of older input, training and result formats; not an alternative maintained study pipeline |

## Maintained entry points

The canonical renderer is `extraction.integrated_prompt`; exact prompt identity remains `joint-inferable/2.0.0`. `extraction.joint_extraction` retains one runtime for the three frozen configurations. The machine keys A/B/C remain in existing configurations because changing those keys would change scientific and execution identities. New prose uses the scientific approach names. `execution.runtime_binding` preserves both extraction and semantic binding dispatch, early CUDA checks, resource gates and partial semantic-output sealing.

The canonical scripts are `scripts/slurm/experiment_runtime.sbatch`, `model_validation.sbatch`, `encoder_validation.sbatch`, `scripts/measure_linguistic_certainty.py` and `scripts/analysis/scientific_analysis.py`. Previous script filenames delegate to these implementations. Original submitted scripts and execution checkouts are not modified. New use of this checkout requires private site bindings and its own source-bound execution authorisation; see [execution interfaces](execution_interfaces.md).

## Compatibility and retirement boundary

Import aliases in the package root deliberately retain the old filenames. They contain no scientific implementation. Running an old module with `python -m` delegates to its maintained module. Descriptive function names replace `stage4c_fields`, `stage7_hierarchy_contract` and the profiling-specific approval helper names, with aliases for historical callers. Serialized contract versions, result fields, class names and checkpoint structure remain stable. Historical checkpoint readers accept their old format; new publication combines atomic completion markers and reader locks with the restricted encoder recovery state.

Legacy implementations represent different historical protocols, not interchangeable current backends. Their removal would break historical processing and is deferred pending dependency retirement. Frozen configuration filenames and external manifests remain unchanged. Active runtime checkouts continue to use their pinned historical commits; no import redirection is installed into those environments. Cross-process recovery is checked with synthetic objects and files only; this consolidation does not certify a neural model restore.

The seven existing README files are active guides for the study, package, scripts, tests, configs, prompts and documentation. They have been reviewed against the physical layout. The new historical index separates chronological records from those guides. Branch retirement requires acceptance of this integration and release of active execution references, as described in the [branch inventory](branch_inventory.md).

The installed console entry points `schema-study-prepare`, `schema-study-evaluate` and `schema-study-analyse` expose these same maintained functions. `schema-study` remains a historical CLI for compatibility and is implemented in `legacy.cli`. Installing the package or invoking help does not authorise data preparation or model execution.
