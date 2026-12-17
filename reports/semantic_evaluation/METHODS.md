# Source-grounded evaluation of structured assertions

## Scope and reproducibility

The source unit is an indexed finding for one document and reference pair. A document can contain multiple pairs, and a pair can have multiple findings. Attribute each information unit to its own finding and propagate the original reference sampling weight to that unit. Preserve document identity for clustered uncertainty estimates. The positive reference frame cannot estimate support for the eventual union of unannotated predictions.

The implementation lives in `schema_study.source_grounded` because the existing compatibility module already occupies the name `schema_study.semantic_evaluation`. All shared code remains read-only. Scripts expect a private results root with an isolated checkout in `repository` and digest-bound references in `resource_records/inputs.PRIVATE.json`. The CPU entry points use that root as the first argument. They refuse GPU jobs. Keep the offline environment and a restrictive file mode. Never commit generated inputs or results.

* `freeze.py` verifies the original selection, all candidate links, schema projections, source hashes, compact prompts and sentence cache. It writes immutable inputs and separate review and linkage tables. An existing file must match byte for byte.
* `preflight.py` verifies the historical encoder files, class order, configuration and results. It tokenises the synthetic contrasts and runs unit tests. `costs.py` compares all diagnostic token IDs with the original CPU environment and counts actual rendered propositions without generating any source evidence. `inventory.py` preserves unavailable observations explicitly.
* `diagnostics_cpu.py` is a separate offline entry point for the synthetic cases. Require approved package, assets, enabled plan and row digests, permission, expiry and a bound CPU job. Use the existing encoder runner once. A prepared file conveys no authority. Never repurpose a study-case pair allowance.
* `receipts.inspect_allocation` checks sealed results, raw ledger, frozen token identities and per-request observations. Preserve failed and truncated attempts. Do not reissue a request on a missing review. `linkage.assess` requires a reviewed, digest-bound set of complete findings. It recomputes deterministic offsets from the exact raw response, links the original sentence measurements, and applies the same reviewed units to all six conditions. Use a separate review record for any proposed amendment. Do not edit model output.
* Use `measure.unique_requests` on the combined observation rows before any authorised NLI. Index results by the exact model-protocol and input-pair key. Retain all observation keys, directions and variants on reconstruction. `measure.coverage` accepts one corpus and one extraction condition at a time. Keep all unavailable cases in the audit.

## Semantic distinctions

Qwen3-8B in BF16 with no study adapter identifies sentences and decomposes findings. Deterministic checks recover source strings, spans, scope and exact entity references. An unresolved alias, out-of-scope atom or truncated output remains visible. A finding that spans non-adjacent sentences requires review before support measurement. An unselected intervening sentence cannot be added automatically. Sentence certainty is retained as a vector of original measurements with truncation flags. No scalar aggregation is primary.

The shared verbaliser uses the first exact mention of each argument or its role identifier in the masked rendering. Generic identity and operational residual descriptions are excluded from biomedical propositions. Each predicted category remains distinct from evidence for that category. Entity typing accuracy, binary detection, exact predicate-set agreement at the condition's own level, agreement after projection to each common coarser level, and strict joint agreement answer different questions. A coarse prediction cannot be projected down to a fine claim.

| Level | Permitted predicate meaning |
|---|---|
| P0 | At least one of the eight P3 alternatives holds. |
| P1 | Positive and negative correlation remain separate. The other six predicates form one disjunction. |
| P2 | Positive correlation, negative correlation, unspecified association and binding remain separate. The other four predicates form one disjunction. |
| P3 | Positive or negative correlation or effect under the BioRED convention, unspecified association, physical binding, comparison, joint treatment, drug interaction and conversion without a specified direction. |

Each pooled predicate is one logical disjunction. Neither the source text nor the renderer licenses choosing a more specific member solely from its parent. Multiple labels generate separate relation propositions. The complete templates and their definition provenance are stored with the private measurements.

**Support** asks whether the verified source finding entails a distinct assertion proposition. Record neutral and contradiction separately. An assertion-free prediction has no support trial. Keep finding-specific links and avoid summing repeated propositions as additional retained information.

**Completeness** asks whether the structured assertion entails each eligible reviewed source atom. Retain conceptual (entity category), relational and contextual counts and their pooled denominator. The primary identity-masked view requires verified spans. The frozen renderer uses Entity A and Entity B, while verified text masks use angle-bracketed entity placeholders. This difference warrants sensitivity checks. Name-based recoverability remains a separate diagnostic. Report the evaluable fraction separately from the entailed fraction. No score is assigned to an incomplete denominator.

**Overall information coverage** equals ΣwK / ΣwN over reference findings, with K retained atoms and N eligible atoms. A valid missed relationship contributes zero retained units for a known denominator. Invalid predictions and unresolved judgements leave unknown retained units. With U such units the known-denominator interval is [ΣwK / ΣwN, Σw(K+U) / ΣwN]. Any unknown source denominator precludes identification over the full population. Conditional completeness restricts both sums to detected reference relationships. Do not combine these three measurements into a single score.

## Sampling, review and interpretation

Use the original BC8 probabilities, strata, seed and inverse-probability weights. For the additional balanced pilot, use seed 13 and six rounds through cells ordered by increasing availability and then corpus and cell name. Within each cell minimise prior use of the document, then marginal feature repetition within cell and corpus, breaking ties with the stable seeded candidate digest. Features are native predicate set, unordered entity-type pair, character length (below 1,200, 1,200–1,799, at least 1,800), total mentions (2, 3–5, 6 or more), joint sentence occurrence and the presence of a target-mention sentence with a raw certainty value below four. The last two features are sampling proxies only. The deterministic selection has no second-stage probability weights. Describe the pilot without population prevalence claims.

Use the accompanying review guide before viewing model identities or machine scores. The diagnostic collection contains twelve minimal contrasts, each in both directions and two identity formats. A null expectation records interpretive uncertainty. Retain the predeclared rationale and raw probabilities. Flag causal strengthening, unlicensed sign or specificity, reversed polarity, lost qualifiers and changes in target identity separately. Neither the diagnostic expectations nor the automated judgements constitute an independently annotated biomedical reference standard.
