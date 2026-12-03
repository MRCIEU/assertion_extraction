# Stage 5I：最终 CUDA 集成与 v2.1 诊断合同

本次在 Stage 5I 659e7e3 上合并 Stage 4S 97a6209 完整历史。docs/README.md 冲突保留双方入口；resource_ledger.py 冲突以 Stage 5I v2.1 为基础，取消 Stage 4S 追加诊断额度接口，并禁止诊断建立独立 v2 账本。未修改 Stage 4S 工作区，未合并 main。

## 唯一资源协议

`ResourceLedger` 保持唯一 canonical path、POSIX lockf、reserve → manifest bind → durable intent → single submission → job bind → one-time claim → terminal sacct。诊断 `workload_scope=cuda_diagnostic` 是 v2.1 phase，要求 `phase_authorisation=explicit_new_execution_phase`、项目审批 digest 和一个精确 `attempt_id/execution_id/retry_of=[]`。独立项目审批约束所有历史实际消耗与未结算预留，phase 仅提供局部上限；全项目并发一。120秒诊断 phase 不能执行科学工作，也不能复用历史 smoke 授权。

真实迁移必须显式批准：原账本字节 SHA、完整原 approval/profile/workload bundle、迁移操作、独立项目累计 GPU-seconds、新诊断 phase 及精确执行身份、明确起止时间。准备包建议项目累计3900秒（包含原117秒）和72小时有效期，仅为待批建议，不是已有项目授权。项目总额不是3900+120或所有阶段额度之和。未来科学 phase 需另行授权。

`migrate_to_v21` 在同一锁内核验源字节，创建不可覆盖原始 snapshot 与 intent，fsync 后原子保存 v2.1，再写 committed marker。原失败 job [historical allocation identifier withheld] 的117秒、原审批、失败事件、账目及执行身份保留。相同审批可恢复中断迁移；已完成迁移重入不会覆盖后续消费，不能回退 v2。实现和回归只使用合成临时账本，真实路径仅只读生成待批包。

## 禁用的最小诊断

approved-project / gpu / normal；gpu:rtx_3090:1；1 node / 1 task / 4 CPUs / 32768 MiB host RAM；120秒上限、单次分配、零请求/训练/tokenizer/模型加载、无重试。`cuda_diagnostic.disabled.PRIVATE.json` 保持 executable=false、reservation_id=null、expires_at=null；三份审批保持 draft，起止时间 null，不能提交。

controller 与唯一 probe 均使用 `${SCHEMA_STUDY_CONDA_ROOT:?private Conda root required}/envs/hf-hpc/bin/python`。probe 使用绑定的 conda.sh 和 activation scripts SHA，通过 `bp1_conda_python.sh` 显式初始化和激活。保留 Slurm 可见性；只记录 allowlisted 环境变量，显式 CUDA init 异常、Torch 二进制和实际设备名/数量/显存/能力/BF16。实际设备和 scheduler 门槛通过后仅执行原32×32 BF16矩阵乘法，完成即退出；失败也退出，不启动其他环境探测。

## 科学执行保留及兼容性边界

合并保留 early CUDA gate 后完整 checkpoint/tokenizer SHA 验证，generic AllocTRES 与 typed TresPerNode 一致性、实际 CUDA 设备门槛。Stage 5I 的单次 LoRA attach、完整 presentations、selected-position logits、正式 checkpoint/resume、生产 batching/cache、allocation deadline 和 runtime observations 均保留。

hf-hpc 的 CUDA-enabled Torch 与历史 BF16 成功已有证据，本轮不重复环境调查。它仍不是冻结科学环境的完整验收：PEFT 缺失；Torch/Transformers/safetensors 版本与旧冻结身份不同，需另行处理依赖并绑定；tokenizer/template/token 身份、selected logits/loss 等价、LoRA 注入及保存/恢复兼容性未完成真实模型验证。历史 A100 MIG 成功不证明完整 A100 LoRA 显存需求。此诊断即使通过也不授权完整 smoke 或正式训练。

## 回归验收

BP1 CPU 回归最终303项模型无关测试及8项张量/lifecycle测试通过，零失败、错误或跳过；没有加载神经模型或权重。覆盖 v2.1 不可变迁移、117秒历史保留、独立项目/phase上限、跨phase并发锁、一次性claim/结算、单一 hf-hpc 启动、失败立即退出、early CUDA gate、生产缓存/批处理与正式恢复。私有详细日志和测试报告仅保留在 BP1。CPU通过不代表GPU诊断或hf-hpc科学兼容性已通过。
