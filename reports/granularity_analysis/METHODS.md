## Measurement and interpretation

### Population and metrics

This audit concerns joint typing and predicate classification for preconstructed pairs in annotated documents. BioRED development is a selection diagnostic. BioRED test and BC8 are separate evaluation populations. The four E2 classifiers have independent fits with seed 13, 18,725 training pairs, ten epochs, 11,710 updates and learning rate 0.00002. Results condition on the fitted models. The two existing Qwen conditions have no role in these paired contrasts.

|Quantity|Unit and rule|
|---|---|
|Binary detection|A nonempty predicate set counts as one positive call, irrespective of type or cardinality.|
|Predicate assignments|For each candidate intersect the reference and predicted sets. Unmatched calls and references contribute FP and FN. Project and deduplicate before scoring.|
|Predicate exact|Equality of sets, including empty against empty. Positive exact restricts the numerator to positive references.|
|Strict assertion|A correct positive predicate occurrence also requires both entity types in canonical order. Empty sets generate no assertion.|
|Joint exact|Both entity types and the whole set agree, including negative candidates.|
|Entity accuracy|Correct arguments divided by twice the candidate count. One valid call per argument makes micro precision, recall and F1 equal to this fraction. Abstention can break the identity. E0 typing is uninformative.|
|Availability|Count missing or invalid rows separately. None occurred in these four conditions.|
|Micro and macro|Pool counts for micro P, R and F1. Mean class F1 over labels with positive reference support for supported macro. The scorer sets undefined class ratios to zero. Report the support alongside.|

The audit independently reconstructs the numerators and denominators in extraction_evaluation/joint_scoring.py and checks the accepted metrics without rounding. Positive discrimination is reported among the intersection detected by all four models, among each model's own true binary detections and across every candidate. The first fixes the denominator but selects for detectability. The second changes case mix. Only the third counts missed detections and calls on negatives. Confusions preserve full sets.

### Cohorts and uncertainty

Candidate IDs and source hashes link each record to a frozen population. A and B follow source offsets and have no biological direction. The directional indicator denotes positive or negative correlation polarity only. Positive predicates have a singleton category at a coarser level if their bin contains one native label. A descriptive rarity flag uses fewer than 100 training assignments. Training exposure counts candidate arguments or unordered concept pairs, including negative candidates, with separate document counts. E5 residual membership indicates unresolved classification. The private records also retain every intermediate assignment.

Whitespace words, WordPiece positions, indexed sentences, annotation records, distinct spans, normalised IDs and candidate counts describe each document. Target frequency counts distinct spans per argument. Shared offsets with multiple concept identifiers indicate possible ambiguity. Distance is the minimum sentence index difference or intervening payload length across target mentions. Overlap yields zero token gap. These measures cannot locate scientific support. Exact within-document sentence-text matches provide keys for optional read-only certainty linkage. No certainty has been assigned to a relation.

Each new paired difference is (P0 only − P3 only) / eligible candidates in that stratum. Resample all eligible documents with replacement within each split and reference sign, carrying all their paired observations together. Use 2,000 draws with seed 13 and 2.5th and 97.5th percentiles. Exclude empty strata per draw, report valid counts, suppress intervals below two documents and flag fewer than ten documents or five discordances. Rare or constant cells may give misleadingly narrow intervals. Reuse the accepted document bootstrap for F1. These exploratory intervals have no multiplicity adjustment and omit training-seed uncertainty.

Shannon entropy uses empirical probabilities and base-two logarithms. A refinement count includes each member of an observed parent with multiple observed children. Counts measure exposure to a split, even if one child remains residual. Unique concepts use the normalised identifier with native type once per split. The weighted analysis counts every candidate argument. Predicate entropy counts positive labels after within-candidate set projection. It excludes empty sets. Ratios use unrounded values.

### Computational path at d3ec849

Source references below are relative to src/schema_study.

1. datasets/joint_preparation.py (84–111) and design/joint_contract.py (20–48) build annotation-scope pairs of distinct usable concepts and order distinguishable mention signatures. design/study_package.py (119–145) uses extraction/integrated_prompt.py (1–19). The system instructions and ordered permitted labels with definitions are serialised as canonical JSON. The marked source is checked separately. A historical prompt renderer changes the length and is inappropriate for reconstructing the formal inputs.
2. models/joint_encoder.py (12–136) encodes the complete plain title and abstract independently of the schema. The encoder receives no target marker tokens. Offsets locate target subwords. Each 512-position window has CLS and SEP with up to 510 payload tokens, stride 446. Positions restart in each window. There are no mixed windows or cross-window attention. Logical length includes one pair of specials per segment. Processed length includes 64 repeated positions per additional window and specials in every window.
3. models/joint_encoder.py (147–215) applies one shared 12-layer, 768-dimensional BiomedBERT encoder to all windows. Occurrences of a token in overlapping windows are averaged before pooling. Each segment contributes half the context mean. A target vector averages subwords within a mention and then weights mentions equally. The shared entity classifier takes the target and context, with 1,537 parameters per category. The predicate classifier takes A, B, their elementwise product, absolute difference and context, with 30,728 parameters at P3. It never receives predicted entity classes. Argmax uses the first tie. Sigmoid scores at or above 0.5 produce a set.
4. extraction/joint_extraction.py (368–521) backpropagates mean argument cross-entropy plus mean predicate binary cross-entropy through both segments. Empty sets have all-zero predicate targets. FP32 trainable weights use BF16 autocast. Independent microbatches of one divide by the actual accumulation length, usually 16 and finally five per epoch. Clip the gradient norm at one, update AdamW and the scheduler and clear gradients. The earlier epoch wins a development positive-predicate micro-F1 tie.
5. models/exact_inputs.py (6–42) permits token reuse. models/evaluation_reuse.py (4–70) and extraction/joint_extraction.py (491–605) control fixed-checkpoint reuse. With FP32 evaluation, dropout disabled and gradients off, cache a schema mean and up to eight source representations in insertion order. Keys bind inputs, source, model and numerics. Parameter versions and values are checked. Pool targets separately. A checkpoint change invalidates learned states.

### Equivalence boundaries

|Group|Recommendation|Required evidence|
|---|---|---|
|A|Reuse exact tokenisation, deterministic data loading and validated fixed-checkpoint evaluation. Retain reference fallbacks.|Compare ordered IDs, inputs, masks, offsets, boundaries and labels. Check the first epoch and selected checkpoint against the reference on the bound development panel. Require absolute and relative logit tolerances of 1e−5 and identical discrete predictions.|
|B|Treat evaluation reordering, batched windows, altered reductions and training graph sharing as proposals.|Check identity restoration, numerical order, logits, decisions and real end-to-end time. Reproduce training dropout draws and RNG consumption, forward losses, each gradient, clipping, parameter updates, optimiser, scheduler and cursor before and after restart. Include a short final group and longest input.|
|C|Exclude shortened definitions, reduced vocabularies, frozen learned embeddings and architectural changes.|These change the scientific intervention.|

Identical token IDs do not ensure identical hidden states during training. Sharing one dropout realisation across examples changes the gradient even within a single accumulation group. Backward normally frees the graph. Retaining it increases memory, detaching loses gradients and later updates invalidate cached weights. Training order, mixed precision, loss normalisation and random streams must remain fixed. A future hardware comparison would need strict restart equality and independent resource approval. No production change is proposed for training.
