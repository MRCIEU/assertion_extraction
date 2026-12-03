# Provisional methods, results and discussion outline

This is an analysis outline, not a completed manuscript. Quantitative representation results and their accepted artifact identities remain in the private BP1 package. Prediction and semantic results are pending execution.

## Objective and methods

The study examines how representation granularity and learning setting affect the correctness, semantic fidelity and epistemic characteristics of biomedical assertions extracted from scientific literature. It asks what distinctions the schema can encode, how well models recover the corresponding assertions, and whether conventional extraction measures reflect semantic support and retained information.

Describe BioRED training and development separately from BioRED test and the external BC8 corpus. State the frozen candidate eligibility rules, ambiguity exclusions and positive/negative retention before reporting extraction performance. The analysed candidate population is narrower than the full annotation population. Historical experiments with supplied entity types provide methodological context and are not part of the new joint task.

Describe the accepted entity hierarchy and predicate hierarchy, their local-to-global cuts, external classification sources, operational residual categories and train-referenced construction. Report concept-weighted and candidate-argument-weighted entropy, effective category counts, incremental information and refinement coverage as properties of the representation. These quantities do not measure how much meaning is expressed in a source sentence.

Define the unified task as joint classification of both candidate entity arguments and the relation label set. Describe the frozen checkpoint and the zero-shot and mixed-schema fine-tuned settings by reference to their accepted execution manifests. State that there is one fine-tuning seed. Use the fixed candidate population for all conditions and retain invalid, incomplete and missing outputs in the evaluation accounting.

Describe candidate-argument and document-entity typing, pair typing, within-entity consistency, relation existence, predicate classification and strict typed assertion measures. Entity typing at E0 is not informative and is not reported as a classification success. Compare conditions in their target spaces descriptively and use deterministic finer-to-coarser mappings for matched common-space contrasts.

Define linguistic certainty, semantic support and semantic completeness using the frozen semantic protocol. Distinguish reference from predicted assertions, conditional completeness from overall retained-information coverage, and unsupported from unlocalisable predictions. Report availability and operational residual exclusions. A reference assertion is not assumed to be a theoretical semantic upper bound.

Use document-paired bootstrap intervals for predefined aggregate differences and the limited multiplicity plan in the versioned statistical protocol. Treat entity and predicate levels as categorical factors. Estimate corpus-specific effects and document-clustered associations between source sentence certainty and extraction success on the explicitly eligible localised subset. These analyses do not identify causal effects or training-seed variability.

## Results structure

1. **Representation characteristics.** Present the accepted hierarchy and classification cuts, category support, both entropy weightings and effective category counts. Report which native types are exposed to training candidates, where refinement occurs, and how classification-resource coverage and residual categories vary. Include positive and negative candidate retention and the native-type-pair breakdown. The BP1 factual supplement contains values copied from accepted outputs.
2. **Conventional extraction performance.** Await the complete prediction ledgers. Present the E×P matrix, failure rates and predefined matched common-space differences. Ask whether finer inputs or outputs change extraction correctness against the same evaluation target; avoid a cross-space model leaderboard.
3. **Semantic fidelity.** Await accepted reference and prediction semantic measurements. Present support, completeness and measurement availability separately. Ask whether classification agreement corresponds to supported assertions and whether extracted assertions retain source information.
4. **Epistemic selection.** Await final finding-to-sentence correspondence and certainty measurements. Present subset coverage, fixed-bin recall and the limited association model. Ask which source statements are represented among successful extractions, while describing localisation-related selection.
5. **Integrated and external-corpus analysis.** Await matched conventional and semantic records. Compare reference representation completeness with realised prediction completeness, F1 differences with information retention, and BioRED with BC8. Describe reference–prediction differences without claiming a causal decomposition.

## Factual interpretation of completed representation work

The constructed schema contains six native entity types, whereas the principal training candidate population exposes four. Refinement depth differs across native types. Residual categories describe the operational limits of classification resources and mapping rules; they are not additional biological findings. Refined levels have greater residual coverage in BC8 than in BioRED. Candidate eligibility also reduces the retained annotation population, with especially reduced Gene–Gene relation coverage in BioRED test. These observations concern representation and population coverage; they do not establish a model performance difference. Held-out descriptive statistics were not used to redesign the schema or candidate selection.

## Provisional discussion

- **Selectivity of structured representations:** distinguish available label distinctions, annotations and text-expressed propositions. Discuss what a fixed schema omits without equating label entropy with semantic completeness.
- **Granularity and extraction difficulty:** interpret future target-space and common-space results together, including sparsity, unequal refinement and operational residuals. Avoid attributing a change to granularity when the compared targets differ.
- **Annotation agreement and semantic fidelity:** discuss supported, neutral and contradicted propositions alongside conventional correctness. Account for incomplete references and unavailable semantic measurements.
- **Epistemic selection:** discuss associations between source certainty and extraction coverage, localisation-related selection and document dependence. Avoid causal language.
- **External resources and corpus transfer:** distinguish within-corpus coverage from external vocabulary transfer and from realised model generalisation. Address the native-type exposure imbalance and candidate retention limitations.
- **Comparability of literature-derived evidence:** discuss how representation choices may affect the comparability of extracted assertions. Any implications for evidence synthesis remain conditional on the completed analyses; clinical benefit and novelty are not established here.
