# Stage 5I 续接：多阶段账本与最终集成准备

本次在已接受的 `fe960f7da65636af507ae9990a47dc14e481968f` 上继续，不重启科学准备。真实 Stage 4S canonical ledger 未读取、迁移、初始化、预留或修改。研究者提供的新事实是：作业 [historical allocation identifier withheld] 在模型加载前 CUDA 初始化失败，消耗 117 GPU-seconds；原额度3900，余额3783，无 outstanding reservation；未执行推理，也未提交 LoRA。这些数值仅用于合成回归，不是本会话的新执行授权。

## ResourceLedger v2.1

仍使用同一个 ResourceLedger 类、canonical path、POSIX lockf sidecar、atomic replace/fsync、durable submission intent。resource_phases 只是纯验证辅助模块，不是第二个资源控制器。v2 旧状态继续受原审批 SHA 绑定；只有显式迁移方法能建立 v2.1。

v2.1 额外保存：独立 project_approval、按审批 SHA 索引的完整 phases（approval/workload/profile）、每个历史 entry 的 phase 映射、迁移授权与证据。原 entries/events/receipts/blocked/accounting 字段保留。项目总额来自明确批准的 resource-project-approval-v1，绝不从阶段额度求和；阶段自身 GPU/工作量额度单独检查。全项目已花费＋所有阶段 outstanding reservations 共同占用项目总额，全项目并发始终为1。增加阶段不增加项目总额。本实现没有自动项目增额或预算重置接口。

新阶段需要 state=approved 的 resource-approval-v1，额外绑定 project_approval_sha256、phase_authorisation=explicit_new_execution_phase，以及 execution_attempts 的精确 attempt_id/execution_id/retry_of 清单。阶段 approval_id/budget_id 不得复用。新阶段可改变同一 cluster/user 下的 account/partition，但必须保留各历史 scheduler/profile；跨 cluster 或 user 扩展仍被拒绝，不能用不完整查询代替项目全局并发检查。

reserve 检查活跃阶段授权、项目授权和期限，分别检查 phase/project GPU ceilings、phase 累计计数、项目所有 open allocations。begin_submission、manifest binding 和 runtime claim 也检查项目生命周期。reconcile 不要求旧授权仍有效，按每个 entry 原 approval/profile/scheduler 结算；117秒失败支出不会消失。snapshot 从账本 created_at 查询，不能从新阶段 valid_from 截断历史。已结算记录的缺失或矛盾仍 fail closed。

## 迁移合同与故障恢复

真实迁移必须另获明确授权，当前仅合成目录测试。调用者先固定源账本原始字节 SHA、原 approval/workload/profile bundle SHA、项目授权 SHA 和新阶段审批 SHA，形成 resource-migration-approval-v1；授权需有 authority/statement/有效期，并绑定同一 canonical target。迁移同时验证独立项目授权与新阶段授权。

在同一 lock 下，migrate_to_v21：验证源文件及内容；创建只写一次、只读权限的原始字节 snapshot 并 fsync；创建不可覆盖的 migration intent 并 fsync；通过现有原子保存写入 v2.1；最后持久化 committed marker。旧账本所有历史开销/预留必须容纳在明确项目总额内。原科学 receipt 必须仍绑定其原 unit 和 artifact SHA。

崩溃后：

- snapshot 后、intent 前：同一授权及相同源字节可继续；源变化则拒绝。
- intent 后、replace 前：普通运行被挡住，只有相同明确授权的迁移恢复可继续。
- replace 后、committed marker 前：不允许正常预留；相同授权可验证完整证据后补完 committed marker。
- 已完成迁移：重入只验证并返回当前状态，不能覆盖此后新增的支出/预留。只读 snapshot 不作为自动恢复源。
- 缺失/损坏 snapshot、错误源 SHA、不同授权、历史支出丢失或 v2 回退均拒绝。ledger 丢失但 migration markers 仍在时，initialize 不能创建新账本。

没有 rollback 方法；不可通过恢复旧 snapshot 清空资源使用。此合同防止受支持 API 的自动回退，不宣称防御拥有文件系统管理员权限的任意篡改。任何损坏需单独审阅，不能自动修补或猜测成本。

## 重试与已接受结果

执行身份跨 phase 全局唯一，attempt_id 也不可重用。失败重试需要新 proposal（含新的 attempt_id、retry_of）、新 execution_id 和阶段审批中该精确 attempt。retry_of 必须包含全部且仅有碰撞的已结算失败尝试；open/successful/缺原始失败 accounting 的工作拒绝重试。新尝试输出目录不得覆盖旧目录。原失败 entry、117秒成本、日志与 receipt 均保留。

已接受的科学 unit 不能因为 phase 或代码版本变化而重跑。reusable_outputs 返回原 receipt 引用，不创建新预留。科学 key 保留 model、actual adapter、environment、backend、decoding、token/items 和训练步组成，忽略单纯 repository_commit 变更。若科学资产实质变化，不能把它伪装成旧 unit ID；这是另外的明确研究决定，不由 phase 切换推断。

## 合并后的 Stage 4S 生命周期

固定的 `d992f1df1a75b779e95f5951be601052c8372176` 及其所需历史已整合到本专用分支。没有修改 Stage 4S 活动工作区或自行修正 CUDA launcher。四处冲突决策：

| 文件 | 合并结果 |
|---|---|
| production_lora.py | 保留 Stage 5A checkpoint_sink/interval、全局恢复步数和显式 optimizer kwargs；Stage 4S 单 attachment/已有 adapter 验证、init/batch/update/checkpoint observers 同时保留。计时 wrapper 调用正式 sink，避免重复发布同一步。恢复用的辅助 optimizer 也显式传入配置。 |
| stage4_integrated_execution.py | 同时保留 smoke 权限、生产 prefix 构建门控、资产/load 观察及 formal adapter 推理入口。训练 loader 只返回 base，唯一注入归 fit；snapshot 查询完整账本历史。 |
| bp1_runtime.py | 保留 Stage 4S failure/GPU observations 与 Stage 5I production_wave 分派、Slurm 剩余时间；不更改环境 activation 或 GPU GRES 规则。 |
| docs/README.md | 保留原各阶段链接，并新增本次说明。 |

assistant_loss 的 selected-logits observer、prepared_qwen 的 verification/load timing、bp1_smoke 的完整 cyclic presentations 自动合并并复核。正式 fit 仍直接消费冻结的完整 stratified_once schedule；smoke 的 cyclic repetition 不用于重采样正式训练。

最终环境修正尚未接受和整合。后续必须审阅环境 activation、typed/generic Slurm validation、早期 CUDA 初始化与实际成功观测，保留本次正式 checkpoint/resume/optimizer、batch/cache 和项目历史查询。当前只证明合成生命周期合同，不能声称 GPU/生产验收通过。

## 减少重复的训练测量提案

combined-training-resume-proposal-v2 取消额外独立三步 throughput run。uninterrupted 0→3 同时提供 throughput reference，再独立 interrupted 0→1，最后 fresh-process 1→3。合计六次执行更新、96 presentations、911248 training tokens，仍用原首三完整 steps、原序/步组成、1171 scheduler horizon、equal-example loss 和固定 optimizer。没有新增 epoch 或改变冻结训练人口。

首选布局是一项有界 allocation 内三个严格串行独立进程：每段退出后再启动下一段，不 fork 继承 CUDA context；恢复进程从磁盘 checkpoint 重建模型、adapter、optimizer/RNG。需要记录 PID/hostname/Slurm ID、checkpoint/environment identity，确认上个进程 GPU 资源已释放，并根据实测剩余时间决定能否开始下一段。仍需三次 base load；不能提前声称减少加载成本，潜在收益仅是减少排队/分配开销，须实测。

该布局验证 fresh-process restoration，不验证 cross-allocation 或 cross-node restoration。保留相同六步的三 allocation 备选；跨节点必须实际不同 node，不能仅凭不同 job ID 推断。一次 allocation 的结果不能单独批准跨 allocation 正式训练。最终采取哪种布局及 walltime/GPU budget，仍取决于 Stage 4S 成功运行的 load/step/memory/checkpoint/restore 数据和明确审批。

所有提案 disabled/unapproved，GPU budget 为 null。恢复序列化精确检查与独立 trajectory 的预声明容差保持原合同，不能事后放宽。

## 验证与交付边界

新增合成测试覆盖3900/117/3783、phase/project overflow、phase累计支出、不同phase并发进程竞争、旧预留、过期授权结算、原 scheduler scope、uncertain submission、失败成本、显式retry、accepted reuse、duplicate execution、migration crash/idempotence/corruption/rollback/blocked state。原 accounting/locking、正式 checkpoint/cursor/schedule、batch/cache、strict parser 与新增 Stage 4S tensor fixture 一并回归。测试不会访问真实 ledger，不加载神经模型，也不提交 GPU。

本次交付是多阶段实施和已知生命周期修正的准备完成；实际迁移、新phase执行审批、最终环境修正、GPU成功实测与正式实验授权仍缺。不存在新的CUDA诊断执行许可。
