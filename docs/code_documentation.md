# Code naming and documentation conventions

Name new code for a stable scientific responsibility: dataset preparation, entity projection, assertion scoring, source support, paired analysis or checkpoint preservation. Use `snake_case` for Python modules, functions and variables and `PascalCase` for classes. Use explicit units such as `allocated_bytes`, `elapsed_seconds` and `input_token_count`; distinguish logical from allocated storage, examples from presentations, and physical GPU time from allocation time.

Use the accepted dataset, split, model and condition identifiers at interfaces. Descriptive display labels may accompany these values but must not replace serialised keys, enumeration values, prompt markers, checkpoint fields or hashed content. In particular, argument markers and group identifiers have different roles even when both use letters. Historical `stage`, `round`, version and scenario identifiers remain valid compatibility names, not preferred prose headings.

Docstrings should state the scientific purpose, required inputs, output contract, units and material limitations. Explain assumptions such as supplied entity boundaries, multilabel targets, fixed candidate populations, projection direction and no-relation handling. Comments should explain a consequential choice, such as whole-document resampling or why prompt tokens are excluded from loss, rather than restating Python syntax. State which caller supplies authorisation instead of implying that an import grants it.

For example, `paired_document_contrast` is a suitable name for a new independent responsibility, but it is not a reason to rename the existing `formal_analysis_v2.paired_contrast` interface. Likewise, a future storage parameter should specify bytes rather than an ambiguous `size`. Do not implement duplicate functions solely to obtain cleaner names.

## Compatibility and review

Before changing an existing identifier, trace imports, submitted scripts, frozen manifests, serialised checkpoints, accepted results and resume records. A descriptive documentation link is often sufficient. Add a callable alias only when it serves a real caller and preserves signatures, return values, exceptions and identity behaviour; test import and call equivalence. No callable aliases or module relocations are introduced by this documentation revision.

Keep protocol versions, dataset checksums, scientific defaults and metric meanings unchanged during terminology work. A behaviour or scientific-definition change requires its own review and authority. Configuration files and model/environment dependency pins are not documentation cleanup targets.

Human-facing research documentation is written in clear academic English, with coherent explanatory paragraphs. Define abbreviations on first use, link to the [terminology guide](scientific_terminology.md), and distinguish implementation readiness, empirical validation and formal scientific findings. Preserve detailed operational records separately. Conversational handoffs may continue in the researcher's preferred language.
