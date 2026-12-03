# Scientific terminology

Use descriptive research terms in prose, headings and figure captions. Machine identifiers remain unchanged. The names below describe scientific concepts; they do not introduce new metrics, categories or acceptance thresholds.

| Term | Intended meaning |
| --- | --- |
| Biomedical finding | A source-grounded statement about biomedical phenomena, potentially including context, conditions, direction, uncertainty and qualifications that a compact representation may omit. It is not automatically a verified fact. |
| Relational assertion | A structured expression relating entities through a predicate, with the argument types and other information supported by its representation. One assertion need not preserve a whole finding. |
| Entity | A biomedical referent represented through its mentions. A textual mention, a normalised identity and a predicted entity category are distinct objects. |
| Predicate | The relation category connecting an assertion's arguments. The empty positive-relation set is a negative outcome, not a node of the positive hierarchy. |
| Representation | The explicit structure and category definitions used to express selected information about a finding. |
| Granularity | The distinctions retained by a representation. Coarsening merges distinctions; refinement adds distinctions where the accepted hierarchy supports them. Level identifiers do not measure equal semantic distances. |
| Experimental condition | A fixed combination of extraction setting, entity granularity, predicate granularity and the bound scientific configuration. An allocation or job is an execution resource, not a condition. |
| Experimental population | The prescribed eligible documents, entities and candidate pairs on which an analysis is defined, including its exclusions and assessability rules. |
| Native annotation schema | The categories and conventions of the source dataset before the study's representation mappings. It is not a complete inventory of source meaning. |
| Extraction correctness | Agreement with reference annotations under specified matching rules and the target representation. It is conditional on supplied input information. |
| Semantic fidelity | Faithfulness to the source finding, considering what is supported and what is preserved or lost. It is not a synonym for reference-label agreement or an unspecified combined score. |
| Semantic support | Whether the relevant source evidence warrants the content expressed by an assertion. Source support is not proof of truth, replication or scientific validity. |
| Semantic completeness | How much of the relevant source finding is represented, under an explicit source unit, correspondence rule and assessable denominator. Abstraction, omission and distortion must remain distinguishable. |
| Linguistic certainty | The degree of commitment expressed in wording. A model score on a certainty scale is neither a truth probability nor a measure of evidence quality. |
| Evidential strength | The quality and extent of evidence warranting a scientific claim. This task does not infer it from linguistic certainty, entailment scores or reference agreement. |
| Information coverage | The extent to which specified information units are represented or recovered, with the units, denominator and exclusions stated. Annotation-label retention, graph coverage and source-atom recall are different operational measures. |

Information explicitly encoded in an assertion must be distinguished from information a reader or model could recover using external knowledge. The inferable prompt permits existing biomedical knowledge for classification, but such knowledge does not turn an absent qualification into expressed content. Operational residual categories denote unresolved classification under a frozen mapping; they are not new biological properties.

## Research names and compatibility identifiers

| Preferred description | Retained identifier or historical shorthand |
| --- | --- |
| Zero-shot extraction with Qwen3-8B | `A`, `zero_shot` |
| Supervised generative extraction with condition-specific QLoRA | `B`, `independent_qlora` |
| Supervised discriminative extraction with BiomedBERT | `C`, `independent_full_finetuning` |
| Entity or predicate granularity at a specified accepted cut | `E0`–`E5`, `P0`–`P3` |
| Model execution validation | Hardware-validation and functional-smoke records with their original identities |
| Computational performance assessment | Profiling and throughput records with their original identities |
| Formal experimental execution | Approved condition-specific training and evaluation |
| Research data and model preservation | Retention and archival records, including historical scenario identifiers |
| Statistical analysis | Matched contrasts, document bootstrap and scientific interpretation |

Use identifiers alongside descriptive names when locating an exact artifact; do not use them as the primary research explanation. Entity argument markers `A` and `B` are also part of the prompt contract and must not be confused with experimental group identifiers. Historical scenario letters have local meanings and are not scientific setting names.

Define technical abbreviations at first use in each standalone research document. Retain established names such as quantised low-rank adaptation (QLoRA), NormalFloat four-bit (NF4), Brain Floating Point 16 (BF16), natural language inference (NLI), checkpoint, bootstrap and Slurm. Use established terminology rather than inventing replacements for these methods.
