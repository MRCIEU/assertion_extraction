# Representation and Extraction of Biomedical Findings

The [integrated research guide](docs/current_analysis.md) identifies the maintained entry points, frozen comparison and offline checks. Historical execution plans describe earlier designs.

## Research overview

This study investigates how representation granularity affects the extraction and interpretation of literature-derived biomedical findings. A relational assertion expresses selected information about entities and their relationship. Its category definitions determine which distinctions can be expressed, which information is merged, and what a model is asked to predict. Agreement with reference annotations is therefore assessed alongside the separate question of how faithfully a representation conveys the source finding.

The study compares zero-shot extraction, supervised generative extraction and supervised discriminative extraction across a common representation matrix. The scientific variable is entity and predicate granularity. This is not a general benchmark of adaptation techniques. The [terminology guide](docs/scientific_terminology.md) defines the distinctions used throughout the documentation.

## Datasets and experimental population

BioRED provides training, development and held-out test data. BC8 is the external evaluation corpus and is not used for training, prompt optimisation, hyperparameter selection or checkpoint selection. Exact releases, checksums, exclusions and candidate identities are bound by the accepted external data manifests; older configuration files do not replace those records.

The task is **joint entity typing and multilabel relation classification given untyped entity boundaries**. Each example contains an eligible entity pair in a complete title and abstract, with all target mentions marked in a fixed order. The models receive the same source content, untyped boundaries, instructions and category definitions. They predict the two entity types and the set of applicable positive predicates. An empty predicate set denotes no annotated relation and is separate from the positive predicate hierarchy.

Entities and candidate pairs are supplied. Entity discovery, linking and candidate discovery are not predicted, so evaluation is conditional on this experimental population. Concept identifiers, reference types, resource lookup assignments and reference relations are excluded from model inputs. Repeated mentions are retained; pairs outside the annotation scope are not converted into negative examples. The frozen undirected BioRED relation convention, including its treatment of Conversion, remains unchanged. Reference annotations are not assumed to capture every relevant aspect of a finding.

## Representation granularity

The accepted design contains six entity granularity levels and four predicate granularity levels. Entity categories progress from a common root through broader and native-type distinctions to resource-informed refinements, retaining explicit unresolved categories. Predicate categories progress from any positive relation to increasingly differentiated partitions of the native predicates. Exact labels, definitions, parent relationships and mappings are supplied by the accepted schema rather than reconstructed from level names.

The current global cuts form a complete six-by-four matrix. Local branches, unchanged categories, residual categories and sparse support remain in the design. The cuts are not equally spaced numerical quantities. Predictions may be evaluated in their native representation or deterministically projected to a valid shared coarser representation. A coarse prediction cannot supply a finer distinction that it did not express. Resource-derived labels and unequal refinement introduce interpretation limits: annotation agreement is not proof that every fine label can be inferred from the supplied text.

## Experimental design

| Extraction setting | Model and learning method | Conditions |
| --- | --- | ---: |
| Zero-shot extraction | Qwen3-8B, without supervised adaptation | 24 |
| Supervised generative extraction | Qwen3-8B with condition-specific quantised low-rank adaptation (QLoRA) | 24 |
| Supervised discriminative extraction | BiomedBERT with condition-specific full fine-tuning | 24 |

These are 72 primary scientific conditions, including 48 independent supervised training conditions. Each trained condition starts from its intended base model with one fixed training seed, 13. Every condition is evaluated on BioRED test and BC8, giving 144 formal condition–dataset evaluations; development evaluation has its separately defined training and selection role.

The two Qwen settings are intended to share the pinned base model, tokenizer, non-thinking chat template, four-bit NormalFloat (NF4) representation, double quantisation, Brain Floating Point 16 (BF16) computation and decoding settings. Supervised adaptation adds an independently trained adapter for each condition. Its fixed final checkpoint is selected; BiomedBERT uses development-set predicate performance for checkpoint selection. The [accepted configuration summary](docs/accepted_study_configuration.md) records the fixed scientific choices and their sources. Matching intended precision does not establish measured hardware feasibility, and earlier BF16-only measurements do not establish equivalence to NF4 execution.

BiomedBERT receives the full source and the same instructions and definitions through complete overlapping windows. Its restricted attention span and document/schema pooling differ from Qwen's computation. These differences must remain explicit when comparing approaches. Few-shot learning, other Qwen sizes, separate BF16 adaptation experiments, hyperparameter sweeps, multiple training seeds and DrugProt are outside the current formal design.

The native reference is E2/P3. Varying the entity level at P3 and the predicate level at E2 gives nine distinct schemas per method, since the two axes intersect at E2/P3. This defines 27 priority conditions. The other 45 combinations allow investigation of interactions.

## Evaluation

Conventional evaluation measures agreement with the frozen reference annotations: argument typing, relation detection, predicate classification and strict typed-assertion matching, with micro and macro summaries and per-class support. Native-level results and common-level comparisons answer different questions and are reported separately. Missing, duplicate, invalid and failed outputs remain visible in coverage accounting; they do not become correct negative predictions. No entity-recognition or unconditional end-to-end extraction score is claimed for a task with supplied boundaries and candidates.

Semantic evaluation addresses source-grounded support, completeness of the represented finding, linguistic certainty and information coverage. Support asks whether the source warrants what an assertion says; completeness asks what relevant source information it preserves or omits. Linguistic certainty describes expressed commitment, not truth or evidential strength. Information recoverable from external knowledge is not automatically information explicitly represented in an assertion.

The conventional scoring, projection and paired-analysis implementations have CPU validation with deterministic fixtures. This establishes software behaviour, not formal model performance. Sentence-level linguistic-certainty measurements have separate accepted execution evidence for the prepared source inventory. They do not establish finding-level semantic fidelity; finding linkage and source-quality review remain necessary. A provisional entailment instrument is being assessed in both directions. Its synthetic controls exposed false entailment for association converted to causation. Corpus-level support and atomic recall remain unavailable pending source and evaluator validation. The [evaluation interpretation guide](docs/evaluation_interpretation.md) records these boundaries without presenting unavailable measurements as zero.

## Accepted predicate comparison

The accepted conditions comprise all three native models and three additional BiomedBERT models trained at E2/P0, E2/P1 and E2/P2. Across the four BiomedBERT models there are 155,488 evaluation records, including development. Comparing independently trained P0 with P3 projected to binary detection gives the following paired results.

| Corpus | Candidates | Reference positives | Both detect a reference positive | Detection F1 difference, percentage points (95% interval) |
|---|---:|---:|---:|---:|
| BioRED test | 6,275 | 997 | 520 (52.2%) | +6.13 (2.56 to 9.92) |
| BC8 | 26,590 | 5,673 | 2,631 (46.4%) | +9.79 (8.04 to 11.64) |

P0 detected more annotated pairs and produced more calls on reference negatives. These differences describe detection at a common resolution. P0 cannot distinguish native predicate types. Joint detection restricts the comparison to a selected subset of reference positives. Neither the binary gain nor the available label information establishes how much of a source finding the assertion preserves.

## Statistical analysis

Planned comparisons examine entity granularity, predicate granularity, their interaction, supervised adaptation within Qwen and agreement of patterns across extraction approaches. Within a corpus, matched comparisons require a common evaluation population and a valid common representation. Paired bootstrap resampling uses whole documents so that assertions from the same document remain together. The implemented defaults are 2,000 resamples and descriptive 95% percentile intervals; these intervals do not estimate variation between training seeds.

BioRED and BC8 comparisons describe cross-dataset generalisability; their different documents do not form paired observations. Unequal coverage and class support must be reported. Comparisons between Qwen and BiomedBERT do not isolate a causal effect of architecture. Native scores across different target definitions are not directly interchangeable, and descriptive intervals do not establish multiplicity-adjusted confirmatory significance.

## Reproducibility

Accepted protocol, schema, dataset, prompt, tokenizer and model identities are bound to immutable manifests and checksums outside the public repository. Execution records bind the source commit, environment, configuration, checkpoints, predictions and resource authorisation. Research records and private storage or account details are not distributed here. Historical identifiers remain stable for audit and reproduction, even when the surrounding narrative uses descriptive names.

Final accepted models, predictions, selection evidence and scientific records are protected. Rolling recovery checkpoints and lossless prediction packing support active working storage; durable preservation requires verified destination capacity, access and readback. Acceptance of a preservation policy does not enable production cleanup or authorise model execution. See [research data preservation](docs/research_data_preservation.md).

This documentation does not certify completion of the formal experiments or the current state of independent hardware tests. Model execution validation, computational performance assessment and formal scientific results require their own accepted evidence. Existing method references are retained in the [semantic methods record](docs/semantic_evaluation_preparation.md); a publication bibliography covering dataset releases, model methods and the granularity rationale remains to be assembled and verified.

## Repository organisation

The [responsibility map](docs/repository_organisation.md) connects scientific tasks to their maintained packages. The [documentation index](docs/README.md) separates current research guidance, operational contracts and historical records. [Configuration guidance](configs/README.md), [prompt guidance](prompts/README.md), the [package guide](src/schema_study/README.md), [script guide](scripts/README.md) and [test guide](tests/README.md) describe their inputs and outputs. Future contributions should follow the [code documentation conventions](docs/code_documentation.md) and [scientific reporting guide](docs/scientific_reporting.md).

The package now separates `datasets`, `representation`, `models`, `design`, `extraction`, `extraction_evaluation`, `semantics`, `analysis`, `execution` and `preservation`. Historical formats live under `legacy`; old flat imports are compatibility redirects to a single implementation. The [reproducibility index](docs/reproducibility_index.md) records the incorporated source versions and the [branch inventory](docs/branch_inventory.md) identifies execution-protected history. This integration is intended for review before becoming the maintained branch; it does not update running experiments.
