# Repository responsibilities and compatibility

The repository is organised here by scientific responsibility while retaining its existing physical paths. This map describes the accepted formal implementation and the historical components on which it depends. It does not merge independently maintained execution branches or change any frozen identity.

## Responsibility map

| Responsibility | Existing implementation and entry points | Inputs and outputs |
| --- | --- | --- |
| Dataset preparation | [formal_package_v2](../src/schema_study/formal_package_v2.py), [joint_preparation](../src/schema_study/joint_preparation.py) | Accepted source/schema manifests to a shared private data bundle, label projections and condition manifests |
| Representation and granularity | [joint_schema_build](../src/schema_study/joint_schema_build.py), [entity_classification](../src/schema_study/entity_classification.py), [granularity](../src/schema_study/granularity.py) | Frozen category resources and native annotations to explicit definitions, mappings and structural diagnostics |
| Extraction models | [formal_tracks_v2](../src/schema_study/formal_tracks_v2.py) | Common inputs and bound configurations to condition-specific generative adapters or discriminative models and canonical predictions |
| Training and inference inputs | [integrated_prompt](../src/schema_study/integrated_prompt.py), [prepared_qwen](../src/schema_study/prepared_qwen.py), [formal_tokens_v2](../src/schema_study/formal_tokens_v2.py), [formal_encoder_tokens_v2](../src/schema_study/formal_encoder_tokens_v2.py) | Source text and schema definitions to frozen messages, target boundaries, token identities and complete encoder-window coverage |
| Conventional evaluation | [formal_evaluation_v2](../src/schema_study/formal_evaluation_v2.py) | Reference targets, predictions and schema to native/common-space scores, validity accounting and document statistics |
| Semantic evaluation | [semantic_evaluation](../src/schema_study/semantic_evaluation.py), [semantic_measures](../src/schema_study/semantic_measures.py), [source_references](../src/schema_study/source_references.py) | Source passages, assertions and explicitly supplied judgments to correspondence records, measure contracts and aggregation; application validity is separate |
| Statistical analysis | [formal_analysis_v2](../src/schema_study/formal_analysis_v2.py) | Accepted evaluation records and matched units to granularity contrasts, document-bootstrap intervals and report tables/figures |
| Computational execution | [formal_governance_v2](../src/schema_study/formal_governance_v2.py), [resource_ledger](../src/schema_study/resource_ledger.py), [bp1_formal_v2.sbatch](../scripts/slurm/bp1_formal_v2.sbatch) | Approved manifests and measured runtime parameters to governed execution and acceptance records; the canonical ledger remains the sole resource authority |
| Research data preservation | [checkpoint_retention](../src/schema_study/checkpoint_retention.py), [prediction_storage](../src/schema_study/prediction_storage.py), [storage_readiness](../src/schema_study/storage_readiness.py), [storage_preservation](../src/schema_study/storage_preservation.py) | Complete outputs and capacity evidence to safe publication, lossless packs, storage gates and verified preservation inventories |
| Documentation and tests | [documentation index](README.md), [test guide](../tests/README.md) | Scientific and implementation contracts to explanatory documentation and deterministic software checks |

## README audit

All seven tracked README files in this accepted checkout were reviewed. None is used as an immutable execution receipt. Earlier text remains available in Git history; historical protocol files and script paths remain in place.

| README | Purpose and treatment |
| --- | --- |
| [Root](../README.md) | Active research overview, rewritten around the current task and complete study |
| [Documentation](README.md) | Research navigation, with operational and historical sources explicitly distinguished |
| [Package](../src/schema_study/README.md) | Active module guide, describing current inputs, predictions and evaluation contracts |
| [Configurations](../configs/README.md) | Configuration guidance, separating accepted external scientific identities from historical examples |
| [Prompts](../prompts/README.md) | Prompt documentation, distinguishing the current joint-task renderer from historical relation-only templates |
| [Scripts](../scripts/README.md) | Operational guidance; commands and historical entry points remain identifiable without granting execution authority |
| [Tests](../tests/README.md) | Module validation guidance; software tests remain separate from scientific evidence |

## Overlapping implementations and deferred changes

Several generations of code have overlapping names but different scientific or execution contracts. They are not verified duplicates. The older `formal_prepare`, `formal_train`, `formal_generate` and `formal_analyze` modules describe historical tasks; `formal_preparation`, `formal_training` and `production_*` also contain accepted preparation and execution dependencies. The current matrix is assembled by `formal_package_v2`, executed through `formal_tracks_v2` and governed by `formal_governance_v2`. A shared `formal` prefix alone does not establish compatibility.

The relation-only templates in `prompts/` and the historical `configs/experiments/` matrices are not the current joint task. Older schemas and model-size configurations remain for provenance. The historical `round*`, `stage*` and numbered script paths must not be relabelled in existing manifests. Multiple checkpoint and evaluation modules may serve distinct historical formats and must not be collapsed based only on similar names.

After active jobs finish, a separate dependency review may consider organising physical modules around data preparation, representations, extraction, evaluation, analysis, execution and preservation. Before any move, enumerate imports, command lines, serialised identities, frozen source hashes and accepted-result dependencies; retain verified compatibility paths. Review the historical top-level command-line interface, old training/generation scripts and configuration examples for clearer discovery or eventual retirement, with explicit reproducibility requirements. No deletion or migration is authorised by this list.

For now, descriptive navigation and module docstrings provide the scientific organisation. No parallel implementation, callable alias, module relocation, configuration rewrite or legacy removal was needed. Submitted jobs and external execution checkouts continue to use their original paths and identities.
