# Study agreements

Records the schema, the candidate rules, the training contract, and the scoring rules that the code is written against.

Method: Five agreement files plus the research plan and the list of decisions still open. Gold labels are read from the candidate tables, not from prediction files.

| Agreement | Fixes |
| --- | --- |
| Schema | Levels, membership, and rollup |
| Data and inputs | Splits, exclusions, context budget |
| Experiments | 48 fine-tunes, prompt matrix, seeds |
| Evaluation | Micro-F1, retention, document bootstrap |
| Files and records | What is kept and what is not overwritten |

DrugProt prior use for tuning is unconfirmed. Human review and the external API are not part of this tree.

## 联合 entity typing / relation classification

新的 given-span 联合任务使用 [版本化接口规范](joint_task_interface_v1.zh.md)。该接口供独立的模型环境、执行、预算和语义评估分支接入；历史 RE 输入及主谓词 schema 保持原身份。真实 schema/候选/训练/预测产物必须从获批外部 manifest 读取。准备完成不代表 GPU 执行授权。

Stage 4D 的独立资源规划接口见 [统一资源审批、预算和记账](resource_accounting.md)。历史实验矩阵不构成新任务的工作量或执行授权。
## 并行语义评价准备（2026-12）

[语义评价接口与方法核验](semantic_evaluation_preparation.md) 适用于 Stage 4A 的 post-prediction 测量准备。该协议不启动上文历史训练矩阵，也不继承旧 evaluator 训练/比较授权；资源统一交给 Stage 4D。

## Stage 4I 集成

[集成来源、显式 prompt 版本与执行边界](stage4_integration.zh.md)。完整历史已合并；GPU 执行仍要求独立审批与所有真实验收门槛。

- [Stage 4R 资源锁修复与审批准备](resource_lock_remediation.zh.md)
- [Stage 5A 正式训练、checkpoint 和评估执行准备](formal_execution_preparation.zh.md)

- [Stage 5I：生产集成与实测准备](production_integration.zh.md)

- [Stage 4S 有界功能 smoke 与授权门槛](stage4s_functional_smoke.zh.md)

- [Stage 5I 续接：多阶段资源连续性与最终整合](resource_phase_continuity.zh.md)
- [Stage 4S CUDA 环境与启动器修正](stage4s_cuda_correction.zh.md)

- [Stage 5I 最终 CUDA 集成与 v2.1 诊断合同](final_cuda_integration.zh.md)

- [Stage 5I 功能 smoke 工作包 v2](functional_work_package_v2.zh.md)
