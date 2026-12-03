# Biomedical representation and extraction software

This package connects accepted biomedical source records and representation hierarchies to a shared extraction task, three model approaches, evaluation and statistical analysis. The supplied untyped boundaries and candidate population are part of the experimental input. They are not model predictions. Scientific identities originate in the accepted external manifests and are verified before computation.

The maintained implementation lives in `datasets`, `representation`, `models`, `design`, `extraction`, `extraction_evaluation`, `semantics`, `analysis`, `execution` and `preservation`. The [responsibility map](../../docs/repository_organisation.md) identifies their principal interfaces. The flat Python files are compatibility redirects. Older scientific formats remain under `legacy` for reproduction, without defining the current protocol.

Importing the package does not load model weights or submit work. Training, inference and semantic model calls remain behind their existing execution gates. Resource accounting uses the canonical ledger; storage preservation is not a second resource controller. The [execution guide](../../docs/execution_interfaces.md) explains private site binding and the separation between code installation, input acceptance and execution authority.

Conventional correctness, semantic support, completeness and linguistic certainty are separate outcomes. Synthetic checks of these interfaces are implementation evidence, not scientific results. Consult the [terminology guide](../../docs/scientific_terminology.md) and [evaluation interpretation](../../docs/evaluation_interpretation.md) before interpreting outputs.
