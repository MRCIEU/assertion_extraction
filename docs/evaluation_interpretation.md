# Extraction and semantic evaluation

Evaluation receives predictions, frozen reference targets and the prescribed experimental population. Conventional scoring produces annotation-agreement metrics; semantic analysis relates representations to source findings. These outputs should inform one another without being renamed into the same measure.

## Conventional extraction evaluation

The common evaluator validates every model's output as two entity types and a positive predicate set before scoring. It reports argument typing, relation detection, predicate classification, strict typed assertions, joint exact match, class support and relevant consistency diagnostics. Precision, recall and F1 summaries use the frozen matching and population rules. Typing at the undifferentiated entity root has no informative classification target. Entity discovery and linking are supplied inputs, so named-entity recognition and unconditional end-to-end extraction metrics are not claimed.

Native-level scores describe the target actually requested. Common-level scores apply a valid deterministic coarsening to both predictions and references. Fine labels cannot be inferred from coarse predictions. Incomparable branches or unequal populations require explicit handling rather than a silent intersection. Native F1 differences across different label definitions do not isolate model quality.

A valid empty relation set is a completed negative prediction. Missing records, execution failures, duplicates, unknown labels and malformed outputs remain distinct. Invalid outputs do not disappear from the denominator. Complete execution and completely valid model output are different acceptance questions: model-generated invalidity can itself be an observed result, whereas unexecuted examples are not completed scientific observations.

## Semantic interpretation and evidence status

Semantic support assesses whether the source warrants an assertion; semantic completeness assesses preservation of relevant source information. Linguistic certainty concerns expressed commitment. Information coverage must name its source units and denominator. None establishes scientific truth or evidential strength. External knowledge that makes a statement interpretable does not prove that its source qualifications were explicitly preserved.

As of the documentation review on 3 December 2026, the accepted evidence distinguishes the following states:

| Component | Evidence and limitation |
| --- | --- |
| Conventional metrics, projection and paired analysis | Implemented and tested with deterministic CPU fixtures; this is not a claim that the formal extraction matrix has completed |
| Sentence-level linguistic certainty | Execution and measurements for the prepared source inventory have been accepted separately; reuse those records rather than rerunning them. Finding-level interpretation still requires accepted source correspondence and source-quality review |
| Automated semantic support and atomic information recall | Unavailable under the accepted restricted analysis; retain definitions, denominators, masks and diagnostics without filling missing values with zero |
| Source localisation and decomposition | Prepared interfaces and source-quality workflow do not constitute accepted full semantic measurement; further execution has separate requirements |
| Semantic graph and aggregation functions | Software can operate on supplied judgments; synthetic judgments do not validate the neural evaluator or the scientific application |

The earlier directional natural language inference (NLI) candidate failed its application check. Its retained results cannot be promoted into accepted support measurements. Replacement evaluator availability or a published model's reputation does not resolve application validity. No replacement model search or new semantic execution is initiated by this documentation.

Sentence certainty uses the accepted raw regression scale and preprocessing; it is not converted into a truth probability. Existing method references and preprocessing evidence remain in the [semantic methods record](semantic_evaluation_preparation.md). That document is a historical technical record: later accepted measurement and restricted-analysis receipts supersede its execution-status snapshots, not its identities. This checkout does not automatically incorporate code from independently maintained semantic execution branches.

## Statistical interpretation

The current [analysis implementation](../src/schema_study/analysis/condition_comparisons.py) uses whole-document paired resampling for within-corpus comparisons. It requires identical comparison spaces and matched evaluation units; optional common-document analyses disclose their exclusions. Entity and predicate contrasts use valid hierarchy relationships, not numeric distances between level identifiers.

Bootstrap intervals describe test-document sampling uncertainty, not training-seed variability. Cross-corpus gaps are descriptive because BioRED and BC8 documents are not matched. Cross-model differences combine learning, architecture and implementation differences. Report class support, population restrictions and unavailable measurements alongside any quantitative contrast. Follow the [reporting guide](scientific_reporting.md) when interpreting partial or complete results.
