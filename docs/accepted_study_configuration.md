# Accepted scientific configuration

This is a human-readable account of the accepted experiment, not a new configuration or execution authority. It was checked against the frozen external protocol and existing implementation. The protocol, data, schema and condition manifests remain authoritative for exact identities; a documentation edit cannot revise them.

The protocol identity is `formal-three-groups/2.0.0`, with prompt `joint-inferable/2.0.0`. The accepted task supplies untyped candidate-entity boundaries and predicts both argument types and all applicable positive relations. The complete global cuts are `E0`–`E5` and `P0`–`P3`: 24 combinations for each of three extraction settings, 72 conditions, 48 independent trained models and 144 test/external condition–dataset evaluations. These counts describe the accepted artifact, not a hardcoded rule for generating future matrices.

BioRED train is the only training split. BioRED dev supports the prescribed development diagnostics and discriminative-model checkpoint selection. BioRED test and BC8 are held-out evaluation populations. Exact dataset releases, contents and source checksums are read from the external `formal_protocol.lock.json` and `data_manifest.PRIVATE.json`; the dataset YAML files retain historical contracts and are not substituted for these identities.

## Fixed model and learning choices

| Setting | Accepted scientific configuration |
| --- | --- |
| Both Qwen settings | `Qwen/Qwen3-8B`, revision `b968826d9c46dd6066d109eabc6255188de91218`; pinned tokenizer and non-thinking template; intended shared NormalFloat four-bit (NF4), double quantisation, Brain Floating Point 16 (BF16) computation and greedy single-beam decoding |
| Supervised generative extraction | Independent quantised low-rank adaptation (QLoRA) per condition; seed 13; rank 16, alpha 32, dropout 0.05; the seven projection targets recorded in the model configuration; learning rate 0.0001; one full epoch; effective batch 16; paged eight-bit AdamW; mean per-example assistant-token loss; fixed final checkpoint |
| Supervised discriminative extraction | `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`, revision `e1354b7a3a09615f6aba48dfad4b7a613eef7062`; independent full fine-tuning; seed 13; AdamW learning rate 0.00002; 10 epochs; effective batch 16; warmup fraction 0.1; weight decay 0.01; gradient clipping 1; dropout 0.1 |
| Discriminative targets and selection | Shared entity classification head and multilabel predicate head; mean argument cross-entropy plus mean predicate binary cross-entropy; predicate threshold 0.5; development positive-predicate micro-F1 selection, retaining the earlier epoch on ties |

The generative implementation accepts microbatch one with accumulation 16 to preserve the accepted loss contract; larger microbatches are not established merely by exposing a configuration field. Assistant target tokens, including the end-of-sequence token, contribute to loss; prompt and padding positions do not. Independent conditions do not inherit adapters, optimiser state or data cursors from one another.

The discriminative implementation covers the complete source and the same frozen instructions and definitions in separate 512-token encoder windows with 64-token overlap. It pools repeated token coverage before mention aggregation and combines document and schema context with equal weight. These are fixed implementation choices, not an architecture search. Full information access does not imply equivalent attention or contextual computation across models.

Context capacity, valid execution batch sizes, peak temporary checkpoint storage, throughput and GPU feasibility require configuration-bound measurements. Intended settings are not measured results. The original [protocol account](formal_protocol_v2.zh.md), [model implementation account](formal_models_v2.zh.md) and [evaluation account](formal_evaluation_v2.zh.md) retain detailed technical provenance; their historical status statements must be interpreted using later accepted receipts.

## Scope and interpretation

All sparse categories, residual branches and scientifically valid combinations remain included. Positive predicates and the no-relation outcome remain separate. The accepted relation convention is undirected, with stable argument ordering derived from source offsets; this includes Conversion and must not be silently reinterpreted as directed.

The experiment excludes few-shot prompts, other Qwen sizes, separate BF16 adaptation groups, rank or alpha sweeps, architecture searches, multiple training seeds and DrugProt. Historical assets for these settings remain available for provenance. A single training seed limits conclusions about optimisation variability, resource-derived categories limit claims about text-only inferability, and cross-model comparisons do not isolate architecture as a causal factor.
