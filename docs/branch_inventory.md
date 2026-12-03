# Branch and checkout inventory

This inventory was obtained from live remote heads, local branches and registered Mac worktrees, together with read-only inspection of relevant BP1 source checkouts. It identifies commit ancestry rather than inferring obsolescence from names. Every remote head listed below is incorporated through accepted ancestry or an explicit component merge. No branch was deleted, reset, force-pushed or merged into main. The integration branch is `integration/scientific-research-codebase`.

There were 21 remote branches before publishing this integration. Main is a target for a later researcher decision, not a retirement candidate. Execution-protected branches must remain while jobs, recovery manifests or output acceptance refer to their commits, even when their code is incorporated here.

| Remote branch | Exact head at audit | Integration evidence | Retirement recommendation |
| --- | --- | --- | --- |
| `docs/scientific-terminology-20261203` | `a7cdf38b07a6a3ad4d2359072f1fc743c8ce2bce` | Ancestor of integration | Eligible after integration acceptance and reproducibility review |
| `main` | `5e86545eece2aea3280fd9d37c59cd3d84717032` | Ancestor of integration | Keep: maintained target; not modified |
| `planning/wp-f1p-formal-waves` | `442dcc996dcd3ebf9dedc717fe483b5a9d707a21` | Ancestor of integration | Eligible after integration acceptance and reproducibility review |
| `review/entity-hierarchy-redesign` | `4fbc65cd2b4adc21ca8563262fbc1c163e67f5ef` | Ancestor of integration | Eligible after integration acceptance and reproducibility review |
| `review/joint-task-preparation` | `f397f134aaaae22e3ed543af829cba4320972828` | Ancestor of integration | Eligible after integration acceptance and reproducibility review |
| `review/semantic-evaluation-preparation` | `3cbba89c63388750939e8004f8f01add690158bb` | Ancestor of integration | Eligible after integration acceptance and reproducibility review |
| `review/stage00-granularity-assessment` | `8938f331ff5442a7beefe92af38234599c9fe54a` | Ancestor of integration | Eligible after integration acceptance and reproducibility review |
| `review/stage4-integrated` | `2be9bca3fced58a393ccec5605ce8b1915580cfb` | Ancestor of integration | Eligible after integration acceptance and reproducibility review |
| `review/stage4-resource-remediation` | `9628b3ebfd02000ca0fa5a542fb9a0f39caa29bc` | Ancestor of integration | Eligible after integration acceptance and reproducibility review |
| `review/stage4b-model-preparation` | `f0e6d97bf8d8e9b43a52d43137395017d0d3046d` | Ancestor of integration | Eligible after integration acceptance and reproducibility review |
| `review/stage4c-bp1-execution` | `1f5095eab65061b8a39d616e6dfc5d2cd2d32c4a` | Ancestor of integration | Eligible after integration acceptance and reproducibility review |
| `review/stage4d-resource-accounting` | `4aa613b893ccfe0ef81ff59de33a26238bd1ac84` | Ancestor of integration | Eligible after integration acceptance and reproducibility review |
| `review/stage4p-efficiency-preparation` | `809f4851bbe172a8415cd143e6eb90b967c7acc5` | Ancestor of integration | Eligible after integration acceptance and reproducibility review |
| `review/stage4s-functional-smoke` | `97a62091d90349080bde8a030744fc19b90346a5` | Ancestor of integration | Eligible after integration acceptance and reproducibility review |
| `review/stage5-formal-preparation` | `84d481fbb94a7b84e1a7a356381d39fc68f2d81b` | Ancestor of integration | Eligible after integration acceptance and reproducibility review |
| `review/stage5-production-integration` | `71f3aa18c656a345acd7039bca5085ea27a4cd1b` | Ancestor of integration | Eligible after integration acceptance and reproducibility review |
| `review/stage6-semantic-execution-preparation` | `2b67115ee49cd3e3ae7503f669172ed337257fa6` | Ancestor of integration | Eligible after integration acceptance and reproducibility review |
| `review/stage7-scientific-analysis` | `5027bee1f57b6ab5cbfa6bfa356b067e8ffada45` | Ancestor of integration | Eligible after integration acceptance and reproducibility review |
| `review/validation-temporary-concurrency` | `95ac738f47b2ccb8b28c370b91251d0b908f289c` | Ancestor of integration | Keep until active validation and recovery references are released |
| `review/wpf0-final-readiness` | `a727536599bb4bba14da393a19485f29628ef4da` | Ancestor of integration | Keep until active validation and recovery references are released |
| `review/wpf0c-biomedbert-readiness` | `b27a4278671123dee5e9a70d90471b1ee1ce1e29` | Ancestor of integration | Keep until active validation and recovery references are released |

## Local and unpublished work

Twenty registered Mac worktrees were inspected; all pre-existing worktrees were clean. Local formal preparation (`68be9fe34ca0849a1a2f4ad7bec7a492788eb9cd`) and storage (`0a584df9dc83f3091839467cfceda20066bbf5d1`) have no separately named remote heads in this inventory, but both commits are already published through the accepted documentation branch and are ancestors of this integration. Absence of a remote branch name does not imply unpublished content.

| Local checkout branch | Head |
| --- | --- |
| `docs/scientific-terminology-20261203` | `a7cdf38b07a6a3ad4d2359072f1fc743c8ce2bce` |
| `planning/wp-f1p-formal-waves` | `442dcc996dcd3ebf9dedc717fe483b5a9d707a21` |
| `preparation/formal-three-groups-20261203` | `68be9fe34ca0849a1a2f4ad7bec7a492788eb9cd` |
| `preparation/wp-f1s-storage-20261203` | `0a584df9dc83f3091839467cfceda20066bbf5d1` |
| `review/joint-task-preparation` | `f397f134aaaae22e3ed543af829cba4320972828` |
| `review/semantic-evaluation-preparation` | `3cbba89c63388750939e8004f8f01add690158bb` |
| `review/stage4-integrated` | `2be9bca3fced58a393ccec5605ce8b1915580cfb` |
| `review/stage4-resource-remediation` | `9628b3ebfd02000ca0fa5a542fb9a0f39caa29bc` |
| `review/stage4b-model-preparation` | `f0e6d97bf8d8e9b43a52d43137395017d0d3046d` |
| `review/stage4c-bp1-execution` | `1f5095eab65061b8a39d616e6dfc5d2cd2d32c4a` |
| `review/stage4d-resource-accounting` | `4aa613b893ccfe0ef81ff59de33a26238bd1ac84` |
| `review/stage4p-efficiency-preparation` | `809f4851bbe172a8415cd143e6eb90b967c7acc5` |
| `review/stage4s-functional-smoke` | `97a62091d90349080bde8a030744fc19b90346a5` |
| `review/stage5-formal-preparation` | `84d481fbb94a7b84e1a7a356381d39fc68f2d81b` |
| `review/stage5-production-integration` | `71f3aa18c656a345acd7039bca5085ea27a4cd1b` |
| `review/stage6-semantic-execution-preparation` | `2b67115ee49cd3e3ae7503f669172ed337257fa6` |
| `review/stage7-scientific-analysis` | `5027bee1f57b6ab5cbfa6bfa356b067e8ffada45` |
| `review/validation-temporary-concurrency` | `95ac738f47b2ccb8b28c370b91251d0b908f289c` |
| `review/wpf0-final-readiness` | `a727536599bb4bba14da393a19485f29628ef4da` |
| `review/wpf0c-biomedbert-readiness` | `b27a4278671123dee5e9a70d90471b1ee1ce1e29` |

The relevant BP1 checkouts include accepted formal preparation, storage, planning, semantic/certainty, statistical analysis, production profiling, CUDA correction and the active validation sources. Their committed heads are reachable from the integrated history. Read-only comparison found five dirty historical source snapshots: the semantic draft, resource-lock draft, CUDA correction draft and two functional-validation drafts. Their changes either match committed successors byte for byte or precede explicit successor corrections (source hashes, resource-profile routing, adapter lifecycle and observation accounting). They contain no identified additional accepted functionality. These snapshots remain untouched and are not cleanup candidates under this task.

## Protected execution references

Qwen NF4 and QLoRA validation use `a727536599bb4bba14da393a19485f29628ef4da`. BiomedBERT validation uses `b27a4278671123dee5e9a70d90471b1ee1ce1e29`, with submission governance at `95ac738f47b2ccb8b28c370b91251d0b908f289c`. The three jobs were pending at the read-only protection check. Job identifiers, scheduler receipts, private manifests and physical locations remain outside this public inventory. These source checkouts were clean and are not the consolidation working directory.

No unique accepted branch implementation remains outside the integration. Historical protocol implementations and compatibility paths remain for reproducibility, not as competing maintained branches. Retirement is a recommendation after acceptance, terminal validation reconciliation and reference review; no deletion is performed here.
