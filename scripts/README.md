# Job entry points

Slurm scripts for environment checks, weight download, fine-tuning, and generation.

Method: Jobs start with a cleared environment, an absolute interpreter, and the variables set inside the script. Formal training and generation each take one GPU. Scoring after a finished prediction does not call the model again.

| Script | Role |
| --- | --- |
| gpu_formal_train.sbatch | One BiomedBERT run, then its specified evaluation |
| gpu_formal_generate.sbatch | One frozen generation shard |
| cpu_job.sbatch | CPU checks and scoring |
| inspect_env.py | Confirms the job did not import the login environment |

Requesting 8 CPUs on this site still allocates the partition default. The scripts do not change the effective batch size.

## 模型无关的来源清单

`prepare_semantic_inventory.py` 仅在获批存储建立文档/句子/mention/候选 passage 对应和去重 certainty 请求，不加载模型、不提交 GPU。输入合约、私有输出要求和 held-out 限制见 [语义评价准备](../docs/semantic_evaluation_preparation.md)。
