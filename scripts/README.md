# Preparation, evaluation and execution entry points

These scripts connect accepted scientific inputs to the preparation, scoring and governed execution components. They receive explicit file identities and configurations and produce records in approved output locations. The script collection also retains earlier experiments; a filename or executable bit is not evidence that an entry point is current or authorised.

The current formal execution template is [slurm/bp1_formal_v2.sbatch](slurm/bp1_formal_v2.sbatch), which calls `formal_governance_v2` with an external execution manifest. It remains subject to canonical resource approval, measured hardware feasibility and storage preflight. This guide supplies no submission command and does not enable the template. Historical [gpu_formal_train.sbatch](slurm/gpu_formal_train.sbatch), [gpu_formal_generate.sbatch](slurm/gpu_formal_generate.sbatch), [cpu_job.sbatch](slurm/cpu_job.sbatch) and [inspect_env.py](slurm/inspect_env.py) retain their original contracts; they are not substitutes for the revised formal task.

## Reproducible CPU interfaces

The following commands preserve existing module interfaces. Uppercase arguments stand for explicit accepted files or new approved output locations, not default paths. Use an already accepted environment; this guide does not instruct package installation. Substantial preparation, evaluation and bootstrap computation require an appropriate CPU allocation. Reuse completed accepted artifacts instead of rebuilding them for documentation purposes.

```bash
python -m schema_study.formal_package_v2 --schema SCHEMA_JSON --task-root ACCEPTED_TASK_ROOT --output NEW_PREPARATION_DIRECTORY
python -m schema_study.formal_evaluation_v2 --bundle DATA_MANIFEST --condition CONDITION_JSON --split biored/test --predictions ACCEPTED_PREDICTIONS --output PRIVATE_EVALUATION_JSON
python -m schema_study.formal_analysis_v2 --matrix MATRIX_JSONL --evaluations ACCEPTED_RESULT_PATHS_JSON --schema SCHEMA_JSON --output NEW_REPORT_DIRECTORY
```

[prepare_semantic_inventory.py](prepare_semantic_inventory.py) prepares document, sentence, mention and candidate-passage links and deduplicated certainty requests without loading a model. Its explicit corpus, source version, splits and approved output-root arguments protect provenance and held-out boundaries. The [semantic methods record](../docs/semantic_evaluation_preparation.md) explains this contract. Existing accepted inventories and certainty measurements must be reused.

Download, environment setup and legacy model scripts remain historical or operational tools, not actions authorised by this documentation. Do not adapt queued scripts or copy resource assumptions between platforms. The [responsibility map](../docs/repository_organisation.md) records the physical reorganisation deferred until exact execution dependencies can be reviewed safely.
