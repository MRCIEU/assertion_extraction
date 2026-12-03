# Stage 4S：有界功能 smoke 与授权门槛

本分支仅补充既有两个功能 smoke 的授权门槛、私有观测和验收记录。科学输入、模型 revision、BF16、SDPA、non-thinking、seed、固定样本、token 上限及两步 LoRA 范围保持不变。没有新增 profiling 或正式实验。

## 授权与顺序

技术准备通过不等于机构资源使用许可。`functional_smoke_contract=stage4s/v1` 的任务要求共享 approval 同时包含具体研究者授权（含精确 execution IDs 和证据）与对应账户的项目／导师资源许可确认。缺失任意一项，整合入口在资产加载和提交前拒绝。有效期仍由既有 approval/manifest gate 检查。

私有审批包的 `state=draft`、`executable=false`、`reservation_id=null`、有效期 null 在确认前保持不变。建议有效期为研究者确认起72小时；这只是待确认提案，不是开始计时或默示授权。

两项测试共用一个 workload、profile、ResourceLedger v2 与3,900 GPU-seconds总额，并发1。训练单元显式依赖首项 inference 的 accepted receipt。运行仍使用 `stage4_integrated_execution.submit`，不可另写 sbatch 绕过 reserve、manifest binding、intent、job binding、claim 与 reconciliation。

首项结束后须先获取 allocation-level sacct、核验 comment/job/TRES、完成账本 reconciliation，再调用 `inference_accounting_gate` 核对 runtime 完成、8个请求、Slurm COMPLETED、1 GPU、无未结算 reservation、无 blocked 项且剩余预算足够。只有经过这一验收的首项产物才可通过既有 `record_accepted` 记录 receipt，解锁训练 reservation。无效模型回答与 parser failure 单列，不计算八条样本的正式F1。OOM、timeout、identity mismatch等技术失败不得重试或继续第二项。

## 必要观测

`runtime.PRIVATE.json` 原子记录阶段、完成状态、失败类型与私有 traceback；已完成 predictions 和逐条日志保留。分开记录预检查 checkpoint SHA 时间、loader 内再次校验时间、from_pretrained 时间及 device transfer 时间。GPU分配校验前读取可见设备、BF16能力、CUDA build和driver inventory；实际权重加载仍在全部门槛之后。

推理保存原始回答、finish reason、strict parser 状态、每请求精确输入／生成 token 与时间。Torch峰值allocated/reserved显存与当前进程的 nvidia-smi 点采样分列；点采样不冒充峰值。吞吐指标包含本次诊断开销，不作为正式速度结论。

LoRA核对冻结base、目标modules、由Qwen架构维度推导的trainable参数数、真实gradient checkpointing、SDPA、assistant mask与EOS。记录每次实际 `logits_to_keep` 的选中位置数量和返回shape；不允许dense fallback。每次更新检查有限非零梯度、参数实际变化；记录16次累积的microbatch forward/backward时间和每步时间。可选诊断hook不改变历史fit默认路径或学习目标。

现有checkpoint save/readback复用；成功后写入 `SMOKE_ONLY.PRIVATE.json`，明确不能用于正式test/BC8评价。相同进程的restore不得写成fresh-process resume。不得为reload增加GPU作业。

## 交付边界

所有实际报告、approval、manifest、ledger、输出与日志在获批BP1存储。Git只包含通用实现、synthetic tests和本文。许可未确认时状态为 **BLOCKED BY EXECUTION AUTHORISATION**；所有测量结果字段必须为未运行或null，不得把准备测试当作GPU实测。
