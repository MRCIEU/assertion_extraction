# Native-schema computational validation

This implementation retains the accepted scientific configuration and populations. GPU execution is disabled until a renewed project grant and the exact bounded validation purpose have been recorded in the canonical ledger. Numerical budget capacity is not execution authority.

## Historical resource validation

`ResourceLedger.check_runtime_claim` retains the canonical POSIX record lock. It fingerprints actual bytes of the ledger, migration evidence, amendment evidence and supplied runtime bindings. Successful historical validation is reused only while these bytes and the ledger object's approval, workload and profile remain unchanged. Cold reads and changes invoke the original complete `_load` validator. Missing evidence, symlinks, concurrent file replacement and validation failures deny access. Live phase/project expiry, revoked/blocked state, execution/job/manifest identity, claim, budget, concurrency and workload limits are checked every time. Mutation APIs continue to perform the original complete validation under the same lock.

The CPU profile uses valid synthetic migrated ledgers. Report cold cost, repeated median, interquartile range and range separately. CPU gate speedup is not a GPU throughput measurement.

## Encoder input and representation reuse

`ExactEncoderInputs` caches only exact CPU tokenisation, including full source windows, schema definitions, offsets and candidate mention alignment. The cache owns a private snapshot of the verified tokenizer; subsequent caller mutations cannot alter it. Returned inputs are independent copies. Training uses no cached learned representations.

`ExactEvaluationReuse` is restricted to FP32, gradients disabled and every module in evaluation mode. Model parameters and buffers, checkpoint identity, source/schema token identities and numerical execution settings identify each cache. Version and exact-value checks reject parameter changes, including writes that bypass version counters. The retained value snapshots and their comparison overhead are included in the measured memory and runtime. Changed numerical settings, training or autocast also reject reuse. Source overlap averaging, mention averaging, context averaging and the original classification heads are preserved. Window batches of four retain right padding, full attention masks and original within-window positions. They still require empirical numerical acceptance.

The formal evaluation path defaults to the original encoder forward. Enabling reuse requires an explicitly bound acceptance receipt. A fresh cache is built for each development assessment; it cannot survive a training update. Future development assessments persist predictions, logits and per-category counts as well as the unchanged checkpoint-selection score. Partial assessments cannot claim population completion.

## Bounded paired workloads

| Validation | GPU resource | Maximum seconds | Fixed workload |
|---|---|---:|---|
| Encoder reference and reuse | RTX 3090, ≥23,000 MiB | 1,200 | 32 development candidates × four modes + four warm-ups; five isolated optimiser updates / 80 presentations |
| Encoder hardware comparison | A100-SXM4-80GB MIG 1g.20gb, ≥19,000 MiB | 1,200 | Identical encoder workload and accepted update-9,750 checkpoint |
| NF4 adapter inference | RTX 3090, ≥23,000 MiB | 1,800 | 16 development requests × four modes; at most five warm-up presentations and one exact prefix build |

Each allocation requests one GPU, one task, four host CPUs and 32 GiB RAM. The package ceiling is 4,200 allocation GPU-seconds with at most two simultaneous allocations and one attempt per workload. Optional prefix incompatibility is reported without changing its guard. No benchmark update is promoted into formal training.

Encoder modes are original evaluation, schema caching, schema plus document caching and cached window batch four. The training comparison restores the original checkpoint independently for two original-input updates and two pretokenised updates, then restores the first pretokenised checkpoint and replays its second update. The complete scheduler horizon remains 11,710 updates.

Qwen modes preserve the accepted NF4 model, adapter, decoding settings and full frozen token sequences. They are original batch one, pretokenised batch one, batch two and exact-prefix batch one if compatible. Invalid predictions are retained and compared.

## Acceptance and measurement

Encoder acceptance requires FP32 logits within absolute and relative tolerance `1e-5`, identical entity and predicate decisions and identical per-category statistics. Same-device training and restoration require exact losses, parameters, optimizer, scheduler, RNG, gradients and presentation cursor. Cross-device numerical differences are recorded separately; same-device restoration is not evidence of bitwise cross-device portability.

Qwen acceptance requires identical request/input identities, generated token IDs, decoded response, finish status, strict parsed outputs and category validity. A failed optimisation leaves the original batch-one path available. Similar aggregate scores cannot establish equivalence.

The runner retains raw records and per-mode timing, memory, transfer, forward, backward, optimizer, persistence and checkpoint evidence. Nested timings are not additive. End-to-end throughput and terminal allocation accounting are primary. CUDA synchronization costs remain included. GPU utilisation is unavailable unless directly sampled and is never inferred from throughput. A 120-second publication reserve and advance scheduler signal stop work at complete boundaries. Partial execution is never reported as complete validation.

## Commands and authority boundary

The generic entry points are:

```sh
python -m schema_study.execution.efficiency_validation /absolute/approved/manifest.json --validate-only
python -m schema_study.execution.efficiency_validation /absolute/approved/manifest.json
python -m schema_study.execution.efficiency_acceptance /absolute/rtx/output /absolute/mig/output /absolute/comparison.json
```

`efficiency_validation.sbatch` uses the existing explicit Conda activation and offline environment. A manifest must use the existing `bp1-execution/v1` contract and `efficiency_contract=paired-efficiency-validation/1`. The canonical controller must register the approved phase, reserve, bind the immutable execution manifest, persist submission intent, submit once and bind the Slurm job. Direct entry never reserves or submits resources.

The existing bounded research-purpose protocol permits an explicitly approved one-attempt envelope as well as its historical two-attempt envelopes. Validation cannot borrow from unrelated purposes. The project ceiling remains unchanged; its expiry and the added validation purpose require explicit approval. All three private prepared manifests remain disabled until that approval is bound.

## Semantic adapters and continuation

The existing indexed-source parser converts an alias dictionary only when every alias and supplied entity name match exactly. It retains conversion provenance and original values. Unsupported components remain rejected. Source spans must reproduce exact source quotations; entity masking requires explicit verified atom-relative spans. Sentence certainty links only to an exact single source sentence, retaining truncation status. Missing support or completeness remains unavailable, not zero. Structural acceptance never asserts semantic correctness or human review.

Formal continuation remains disabled. It imports the accepted Qwen development/test snapshots, preserves all completed and invalid predictions, and resumes BiomedBERT from the complete update-9,750 checkpoint. Final encoder evaluations depend on completion of all ten epochs and the existing development-selection rule. Resource scheduling and optimisation choices depend on the bounded measurements. No E5 training, new source generation or large NLI execution is included.
