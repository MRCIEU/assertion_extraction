# 三组正式粒度实验：唯一当前协议入口

2026-12-03 的 Master Work Package 优先于历史协议、矩阵和训练安排。本入口与 BP1 生成的 `formal_protocol.lock.json` 共同定义当前正式实验；历史文档仅供来源追踪，不能作为执行条件来源。

三个同等主要组：A=Qwen3-8B zero-shot；B=Qwen3-8B 逐条件独立 QLoRA；C=BiomedBERT 逐条件独立全参数微调。B/C 每条件使用一个 seed=13，从各自基础模型重新初始化。few-shot、其他 Qwen 尺寸、单独 BF16 LoRA、rank/alpha 搜索、多种子和 DrugProt 均不属于当前矩阵。

任务是给定候选实体无类型边界的联合实体分类与多标签关系抽取。所有组使用相同完整标题摘要、全部目标 mentions 和固定 A/B 顺序；预测两个实体类型和 positive relation 集合。`[]` 为无关系，不属于正关系树。模型不预测实体发现、链接或候选发现，不报告 NER 或无条件端到端抽取指标。规范化概念 ID、原生 gold 类型、映射资源和 gold 关系均不进入模型输入。BiomedBERT 编码全部原文及与 Qwen 相同的冻结指令和类别定义，分别通过完整重叠窗口，文档与 schema 的 context 均值等权合并；不做 gold-directed cropping，不缓存训练中的隐状态。窗口注意力范围与 Qwen 不同，是架构比较的明确限制。

schema、映射和候选总体复用已接受 Stage 4A；提示词使用 Stage 4I 的 `joint-inferable/2.0.0`。矩阵通过 `formal_package_v2.make_matrix` 从实际 schema 动态构造，保留全部稀疏条件、局部分支 residual 和零支持类别。类别支持不足不能作为删条件依据。具体维度、版本和 hash 只以外部冻结产物为准，不从旧 E/P 文档推断。

BioRED train 用于训练，dev 用于既定开发用途和 C checkpoint 选择；BioRED test 与 BC8 仅正式评价。B 使用既有保守一轮训练、lr=1e-4、有效 batch16 与 final checkpoint；C 保留历史固定训练参数，修订为联合类型头和多标签关系头。没有超参数搜索。A/B 拟采用相同 pinned Qwen 底座、NF4 double quantisation、BF16 compute、tokenizer、非思考模板和 decoding；旧 BF16 profiling 不证明 NF4 等价或可运行。

评价遵循 `formal_evaluation_v2`，所有模型输出先转换到同一规范表示。native 与合法共同粗层投影分别报告；不由粗类猜细类。missing/invalid/duplicate 不变成合法 negative。配对统计以完整文档重采样，single-seed 的测试 bootstrap 不代表训练随机性，模型差异不作独立架构因果解释。

## 可执行入口

- `python -m schema_study.formal_package_v2 --schema ... --task-root ... --output ...`：在 CPU allocation 构造完整共享 SQLite 数据及条件 manifests。
- `python -m schema_study.formal_tokens_v2 ...`：精确训练 token 统计、已验收 evaluation token 复用、encoder span/window 验证。
- `python -m schema_study.formal_encoder_tokens_v2 --root ...`：复用 Qwen 与 source 验证，补齐 C 每个条件的指令/定义窗口、逻辑长度与处理量，冻结验收前最终身份。
- `formal_tracks_v2.run_condition`：统一 A/B/C 训练和评价，要求实时 canonical resource gate。
- `formal_evaluation_v2.evaluate_bundle` 与 `formal_analysis_v2.generate_report`：共同评价与十章报告。
- `formal_governance_v2`：唯一既有 ResourceLedger 的正式授权接口；科学状态 journal 不计独立预算。

输出位于 BP1 `/user/work/nd23942/project_1_revision/preparation/formal_three_groups_20261203/`。研究文本、IDs、映射、逐条 token 记录与金标准不进 Git。执行从 `formal_resume_manifest.json` 恢复；不得从聊天记录重新拼装科学身份。

当前授权仅为准备。CPU 验证、真实 GPU 硬件可行性、正式资源批准和正式实验完成是四种不同状态。所有提交模板默认禁用，禁止沿用 profiling 授权运行正式矩阵。
