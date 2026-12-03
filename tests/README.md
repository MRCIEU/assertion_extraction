# Validating scientific software contracts

These tests check that data preparation, extraction interfaces, evaluation and preservation implement their stated contracts. They use deterministic examples, synthetic records and mock outputs to produce software-validation evidence. Passing tests does not establish model accuracy, neural recovery, hardware feasibility or completed formal experiments.

The current formal tests cover common candidate loading, independent training conditions, assistant-only loss, native and common-level evaluation, missing/invalid predictions, paired document contrasts and execution gates. Preservation tests exercise synthetic checkpoint publication, reference protection, final exports, lossless prediction packing and capacity checks. Earlier tests remain tied to their historical contracts rather than being silently relabelled as current scientific evidence.

A bounded example using the existing Python environment, from the repository root, is:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:tests python -m unittest test_formal_package_v2 test_formal_evaluation_v2 test_formal_analysis_v2
```

[Test resource accounting](test_resource_accounting.py) checks approval and canonical-ledger behaviour without submitting jobs; its detailed execution instructions remain in the [resource contract](../docs/resource_accounting.md). [Semantic contract tests](test_semantic_evaluation_preparation.py) do not validate a neural evaluator. Gold targets must come from the accepted evaluation population, and synthetic outputs must remain clearly labelled and separate from scientific results.

For documentation-only changes, check links, command signatures, private-information exposure and preserved configuration identities. Import/call equivalence is required if a new alias is introduced. Do not rerun completed profiling or neural experiments merely because prose or docstrings changed.

The [consolidation regression](test_repository_consolidation.py) checks single-module alias identity, unchanged scientific function structure after normalising import locations and configuration bytes, historical class lookup, restricted checkpoint restoration with publication locks, repository-root discovery and old/new command correspondence. Its baseline is a source integration reference, not a preregistration. A passing synthetic checkpoint test does not establish restoration of a trained neural model.
