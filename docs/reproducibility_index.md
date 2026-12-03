# Reproducibility index

Scientific assets retain their frozen identities in approved external storage. This index records the accepted public source versions needed to interpret those identities. Descriptive module paths are listed in the [compatibility map](module_compatibility.json); old imports and commands remain available. Git commits preserve earlier implementations without relabelling them as current scientific results.

| Component | Accepted source identity | Maintained location |
| --- | --- | --- |
| Frozen three-approach study preparation | `68be9fe34ca0849a1a2f4ad7bec7a492788eb9cd` | `design.study_package`, `extraction.joint_extraction`, `models.joint_encoder` |
| Storage and checkpoint preservation | `0a584df9dc83f3091839467cfceda20066bbf5d1` | `preservation` |
| Scheduling and measured-cost planning | `442dcc996dcd3ebf9dedc717fe483b5a9d707a21` | `execution.experiment_waves` |
| Model validation | `a727536599bb4bba14da393a19485f29628ef4da` | `execution.model_validation` |
| Encoder validation and recovery | `b27a4278671123dee5e9a70d90471b1ee1ce1e29` | `execution.encoder_validation`, `encoder_cost` |
| Scoped resource governance | `95ac738f47b2ccb8b28c370b91251d0b908f289c` | `execution.resource_ledger`, `resource_project_amendment` |
| Accepted inference profiling audit | `71f3aa18c656a345acd7039bca5085ea27a4cd1b` | `execution.profiling_acceptance` |
| Semantic interfaces and sentence certainty | `2b67115ee49cd3e3ae7503f669172ed337257fa6` | `semantics` |
| Scientific statistics and reporting | `5027bee1f57b6ab5cbfa6bfa356b067e8ffada45` | `analysis.condition_comparisons`; historical statistical contracts in `legacy` |
| Scientific terminology and documentation | `a7cdf38b07a6a3ad4d2359072f1fc743c8ce2bce` | Maintained documentation |

## Integration decisions

The documentation/storage descendant was the integration base. Accepted validation, planning, semantic, profiling-audit and statistical branches were merged with history preserved. The checkpoint conflict combines storage publication/read locks with restricted encoder training-state serialisation. The runtime conflicts preserve current CUDA/environment checks, production dispatch, allocation deadlines and observations while adding semantic identity dispatch and output sealing even on failure. Documentation conflicts retain the current scientific account and link the historical records separately.

All 38 checked-in non-README configuration and prompt files remain byte-identical to the integrated pre-relocation baseline. Twenty-one selected protocol functions retain their import-normalised AST identities, covering frozen model configurations, condition IDs, candidate ordering, schema/matrix construction, input marking, rendering, output parsing and encoder-window/label contracts. These checks supplement behavioural fixtures; they do not revalidate private datasets or rerun preparation.

Historical research tags may later name `research/formal-design-72` at the formal preparation commit, `research/storage-preservation` at the storage commit and `research/sentence-certainty` at the semantic commit. These are proposed descriptive aliases only: no tag or preregistration was created. Exact commits already provide durable reproducibility references without implying experimental completion.

Accepted predictions, checkpoint hashes, source bundles and ledger entries are not rewritten. New source hashes from relocation are expected; future use requires a separately bound execution identity. Read [execution interfaces](execution_interfaces.md) before preparing such a binding. This integration provides software evidence only and does not establish model performance, neural checkpoint recovery or the validity of unavailable semantic measures.

The earlier statistical branch also contains a two-setting matrix with mixed-schema adaptation. That plan is superseded by the accepted three-approach, 72-condition implementation. It is preserved under `legacy.two_setting_analysis` and `legacy.two_setting_statistics`, with its reporting utility and original CLI available for historical records. The maintained scientific-analysis command uses `analysis.condition_comparisons`; it cannot silently emit the old matrix. This distinction preserves the earlier statistical interfaces without presenting them as the current experimental design.
