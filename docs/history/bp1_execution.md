# Stage 4C：BP1 执行准备与集成接口

本分支从 `4fbc65cd2b4adc21ca8563262fbc1c163e67f5ef` 独立开发，仅负责执行基础设施。没有提交 GPU 作业、加载模型或训练 adapter。提交配置验证与真实 GPU 可行性是不同验收项。私有账户、路径、调度输出、用量和研究记录均留在 BP1，不进入本仓库。

## 交付与当前状态

状态：**BLOCKED — 待 Stage 4A/B/D 接口集成及独立执行审批**。脚本存在不构成执行许可。仓库内两个 JSON 均为 disabled synthetic 模板；`bp1_runtime` 首先拒绝它们，不导入 Torch 或模型。不可将它们改成 `executable: true` 后跳过其他验收。没有合并其他阶段分支。

| 内容 | 交付 |
|---|---|
| BP1 历史提交约定、账户/分区/QOS、GPU 节点、队列、限制、公平份额 | BP1 私有审计和配置报告 |
| `sbatch --test-only` | BP1 私有测试记录；无实际分配；调度快照会过时 |
| 分配核验 | `src/schema_study/execution/bp1_execution.py` |
| 共享启动、离线设置、信号转发 | `scripts/slurm/bp1_common.sh` |
| CPU 准备 | `bp1_cpu_prepare.sbatch` |
| 推理 smoke / 有界推理 | `bp1_inference_smoke.sbatch` / `bp1_inference.sbatch` |
| LoRA smoke / 有界训练 | `bp1_lora_smoke.sbatch` / `bp1_lora.sbatch` |
| 固定测试与测量 | `src/schema_study/execution/bp1_smoke.py` |
| 非执行提案 | `configs/execution/{inference_smoke,lora_smoke}.disabled.json` |
| 合成验收 | `tests/test_bp1_execution.py`；无需模型或 CUDA |

所有脚本共享同一执行入口。私有 profile 提供 account、partition、QOS、typed GRES、1 GPU、CPU、主机内存和 walltime。绝对 Python 路径由 Stage 4B 验收；绝对工作目录、日志路径、manifest 路径由调用者显式提供。使用 `--export=NIL`，不隐式继承登录 shell 环境或密钥，不执行任意激活脚本；若 Stage 4B 环境需要模块或容器，则必须先补充经审阅的启动适配，当前不能假称已支持。TMPDIR 使用作业独立目录，失败后保留；不自动删输入、重排、重试、扩容或嵌套提交。

`sbatch_argv` **只返回含 `--test-only` 的参数列表**，不调用调度器。它不具备正式提交功能。实际提交事务必须在未来整合 Stage 4D 时另行审阅，不能由脚本自行移除这个选项。USR1 提前 60 秒通知，shell 将信号转发给同一 Python 子进程；TERM 终止，训练循环在 USR1 后保存已有进度但不会续跑。临时目录可能保留；清理由拥有者另行处理。

## GPU 选择与理论内存

下表是硬件策略，不是某个账户的已获准分区清单。实际库存、访问和当前状态见 BP1 私有报告。

| 硬件 | 公布显存 | Qwen3-8B BF16 推理 | BF16 LoRA | 轻量 certainty / NLI |
|---|---|---|---|---|
| RTX 3090 | 24 GB | 优先考虑单卡、micro-batch 1 的有界短测试；需实测 | 不认定足够，尤其长上下文 | 在模型版本和用量获批后可候选 |
| A100 | 40 或 80 GB | 3090 不合适时，经新审批再用 | 优先单卡；必须核实实际显存版本 | 通常无需优先占用大显存卡 |
| V100 / RTX 2080 Ti 等较旧卡 | 以实际型号为准 | 本 BF16 路径不作为候选 | 不作为本 BF16 路径候选 | 可能支持其他精度，但属于另行批准的任务 |

显存依据来自 [NVIDIA RTX 3090 规格](https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3090-3090ti/)及 [A100 数据表](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf)。它们不能证明 BP1 某节点安装了哪个版本，也不能证明账户权限。

以下均为**理论量级，不是 BP1 测量**。固定 revision 的 [Qwen 配置](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json)为 36 层、hidden 4096、32 attention heads、8 KV heads、head dimension 128、intermediate 12288。

- 约 8.19B 参数的 BF16 权重约 15.26 GiB，不含 allocator、CUDA context 和工作区。
- KV cache：`2 × 36 × 8 × 128 × 2 bytes × batch × tokens`。单序列 4096/8192 token 分别约 0.5625/1.125 GiB；生成 token 也占 cache。
- 七组投影、rank 16 的 LoRA 参数约 43.65M。若 adapter/梯度均 FP32、Adam 两组 FP32 moment，共约 0.65 GiB；BF16 adapter、master copy 等实现细节会改变实际值。冻结基座不应建立完整基座梯度或 Adam 状态。
- 4096 token、batch 1、36 层，仅每层一份 BF16 hidden activation 的量级约 1.125 GiB。实际计算图保存多组激活，还可能有 attention 矩阵、logits、反向临时区。未优化 attention 的一个 32-head 4096² BF16 矩阵约 1 GiB/层，不能用前述 hidden 数值当训练显存上界。
- checkpointing、SDPA、padding、最大长度、批大小和库版本均影响峰值。本阶段不估造可靠的“24GB 必定可训练”或容量上限。初始 LoRA 固定 4096 / micro-batch 1，若不合适就失败并记录；不自动缩短科学输入或搜索参数。

## 两个 smoke 提案

| 项目 | 推理 smoke | LoRA smoke |
|---|---|---|
| 固定总体 | Stage 4A 提供的至多 8 个请求，小范围已冻结条件 | Stage 4A 提供固定训练子集；仅 BioRED train |
| 计算限制 | 单 GPU，micro-batch 1；每请求 input+output ≤8192，output ≤384 | 单 GPU，micro-batch 1，effective batch 16，累积 16，至多 2 optimiser steps |
| token / exposure 上界 | input 总计 ≤62464，output 总计 ≤3072 | 至多 32 次样本呈现；序列 ≤4096；全序列 token 总计 ≤131072，包含重复呈现 |
| 主机资源提案 | 4 CPU / 32 GiB / 20 分钟 | 4 CPU / 48 GiB / 45 分钟 |
| 最大 GPU allocation 消耗提案 | 1200 GPU-seconds = 1/3 GPU-hour | 2700 GPU-seconds = 3/4 GPU-hour |
| 授权状态 | 未授权 | 未授权 |

两者合计最多 3900 GPU-seconds（13/12 GPU-hour），只是预留建议。计费 TRES、排队时间、Python 时长与 GPU allocation-hours 分开；最终以 Stage 4D 和 sacct 为准。加载/验证/保存也消耗分配时间。无重试；失败的实际分配也必须记账。

LoRA 固定 BF16、无量化、rank 16、alpha 32、dropout 0.05、学习率 1e-4、seed 13、assistant-only loss、gradient checkpointing。这个测试不选择科学 checkpoint、不访问 dev/test/BC8、不进行超参数搜索。只确认该固定长度和 batch 是否成功，不能测出“最大支持长度”。

推理复用 `production_inference.transformers_generate`。记录加载时间、Torch 峰值 allocated/reserved VRAM、实际 input/output tokens、端到端/批次耗时、请求吞吐、format/category valid rate、批槽使用率。Transformers 路径不能可靠拆分 prefill/decode；相关字段为 null，`output_tokens_per_generation_second` 明确包含 prefill。本路径未实现跨请求 prefix cache，标记不支持，不伪造可行性结论。GPU 总进程显存可能高于 Torch allocator 峰值，后续需结合调度/设备监测。

训练复用 `production_lora.collate_rows` 和 `fit`，仅为后者增加可选的 step timing observer，默认历史行为不变。核验 prompt/padding loss mask、有限 loss、非零 LoRA 梯度、每 optimiser step 耗时、实际 token throughput、adapter checkpoint 写入/读回与状态恢复。**同进程恢复不是新进程重新加载实测**，独立记录。中断后的未完成 forward/backward 不会被计成完成的 step；失败阶段的性能记录可能不完整，Stage 4D 仍须记整个 allocation。

## 分配前置检查和接口所有权

运行顺序：disabled 检查 → 精确 commit、clean tree、外置 manifest SHA256、输出不覆盖输入 → Slurm job 查询 → Stage 4D 原子核验既有预留 → Stage 4B 元数据验收 → 设备与资源检查 → Stage 4A 固定输入验收 → 模型加载。

校验真实 job ID/owner/RUNNING、非 array、单节点/任务/进程、account/partition/QOS、CPU/内存/时长边界、禁止重排与 restart、`AllocTRES` 的 generic 与 typed GPU 数，以及 CUDA-visible 数、型号、总显存和 BF16 支持。节点 inventory 或环境变量声称有 GPU 都不足以通过。缺信息直接失败。

`schema_study.stage4_integrated_execution.integrate(plan, refs)` 是**待集成端口，不是已经存在的实现**。未安装该端口时入口必定阻止执行。它需返回以下绑定：

| 方法 | 所有者与要求 |
|---|---|
| `claim_existing_reservation(plan_sha256, job_id)` context manager | Stage 4D：原子验证批准、身份/条件/计数、唯一 ledger、未消费预留、job binding、expiry 与当前调度；异常不释放未确认费用；同一 reservation 不可再次执行 |
| `validate_assets()` | Stage 4B：checkpoint/tokenizer/environment、revision、所有文件校验、offline、BF16/无量化、包版本和环境兼容；此步骤不能加载权重 |
| `prepare_task()` | Stage 4A：冻结小样本及类别词表、输入/条件/哈希、确定长度、训练边界；拒绝超限，不静默截断 |
| `load_assets(training=...)` | 调用 `models.qwen_backend.load_prepared_qwen`；该适配仅转交 Stage 4B `prepared_qwen.load_tokenizer/load_verified_model` 并放置单 CUDA 设备，无旧在线 fallback |
| `classify_output(row, raw)` | Stage 4A 联合任务 parser，至少返回 `format_valid`、`category_valid` 布尔值和完整 status；不修复无效输出 |
| `cpu_prepare(output)` | Stage 4A/B 已批准的 CPU preparation 接口；本分支不定义科学内容 |

推理行：`request_id, prompt, input_tokens`。prompt 必须来自同一冻结 system/user chat template，request_id 仅外部索引。训练行：`request_id, input_ids, prompt_tokens, pad_id`；需由 Stage 4B `render_tokens` 生成，完整输入和完成边界来自 Stage 4A 的同一协议。所有真实行和 ledger 仅在 BP1。

协调时只读检查了 Stage 4B 的 `prepared-qwen-v1`（`execution_configuration`、`verified_identity`、`render_tokens`）及 Stage 4D 的 `resource-approval-v1` / `ResourceLedger` 草稿，未导入或复制另一分支代码。Stage 4D 已有 `reserve/begin_submission/bind_job/reconcile`，但本阶段尚缺原子 `claim_existing_reservation` 运行时接头。未来桥接还需 `resource_contract.assert_runtime_allocation`；不可用本地 JSON 状态冒充 ledger 验证。内容仍在并行修改，必须在集成 commit 上重新验收接口。

## 测试与未完成验收

运行：`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -m unittest discover -s tests -p test_bp1_execution.py -v`。

测试只使用 synthetic fixtures，覆盖各资源/身份不匹配、节点库存与分配混淆、设备数量/型号/内存/BF16、禁用 CLI 提前退出、manifest hash/dirty tree/output 路径保护、重复请求、总 token、训练呈现计数及六个 shell 文件语法。真实 GPU、模型加载、库兼容、吞吐、训练和新进程 reload 尚未测量。旧模型训练测试不在此准备阶段执行。

官方来源：[ACRC 社区文档](https://acrc.github.io/HPC-community-docs/)指出主 [HPC 用户指南](https://www.acrc.bris.ac.uk/protected/hpc-docs/index.html)需要 Bristol 登录；本次公开工具无法访问该受保护页面，不能声称通读。可公开访问的 [MRC IEU HPC 指南](https://mrcieu.github.io/wiki/articles/using-hpc/)用于确认提交/模块/查询方式；当前权限仍以 BP1 实际调度核验为准。[Slurm sbatch 手册](https://slurm.schedmd.com/sbatch.html)说明 `--test-only` 不提交作业、`--export=NIL` 和 signal 选项。账户候选仅在现有本人关联确认后用于 test-only，不使用其他研究组账户。
