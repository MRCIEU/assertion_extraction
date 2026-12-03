# Biomedical assertion extraction and analysis

This package prepares a common experimental population, implements extraction under alternative entity and predicate granularities, and evaluates the resulting assertions. It receives accepted schema/data manifests and condition-specific configurations, then produces model inputs, training artifacts, predictions, evaluation records and statistical summaries. Research records remain outside the source tree.

The current task supplies untyped entity boundaries and candidate pairs and predicts two entity types plus a multilabel positive-relation set. It is not the older relation-only task with gold entity types. The three primary settings are Qwen3-8B zero-shot extraction, condition-specific quantised low-rank adaptation (QLoRA) for supervised generative extraction, and condition-specific BiomedBERT full fine-tuning for supervised discriminative extraction. See the [accepted scientific configuration](../../docs/accepted_study_configuration.md).

## Main interfaces

| Interface | Responsibility |
| --- | --- |
| `formal_package_v2.make_matrix` and `iter_examples` | Derive conditions from the accepted schema and stream common data with separate targets |
| `integrated_prompt.render_messages` and `prepared_qwen.render_tokens` | Preserve exact task messages, non-thinking template and target boundaries |
| `formal_tracks_v2.run_condition` | Execute an authorised condition with independent initialisation and resumable outputs |
| `formal_evaluation_v2.evaluate_bundle` | Validate and score every expected example in native or common representation |
| `formal_analysis_v2.generate_report` | Produce evidence-bound comparisons, tables, figures and completeness reporting |
| `semantic_evaluation` and `semantic_measures` | Define source-grounded interfaces and aggregate supplied judgments without implying evaluator validity |
| `formal_governance_v2` and `resource_ledger` | Bind execution to existing authorisation and canonical resource accounting |
| `checkpoint_retention`, `prediction_storage`, `storage_readiness`, `storage_preservation` | Publish and preserve scientific artifacts with explicit acceptance and capacity checks |

Invalid or absent predictions remain in population accounting. Gold annotations come from the frozen evaluation data, not from a prediction file. Empty positive-relation sets, abstentions and execution failures are distinct. Entity detection is supplied and is not reported as a predicted capability.

The [responsibility map](../../docs/repository_organisation.md) identifies supporting modules and historical entry points. Names containing `formal`, `round` or a version suffix are retained compatibility paths, not sufficient evidence that an interface belongs to the current protocol. Imports and preparation interfaces do not grant model-execution permission. Scientific configuration, hardware feasibility and execution acceptance remain separately evidenced.
