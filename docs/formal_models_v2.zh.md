# 三组正式模型实现

本文件与 `formal_tracks_v2` 配套，只说明实现和未实测边界。它不授权神经执行。

三组共用当前冻结的联合任务：提供完整标题摘要和无类型 A/B 实体提及边界，预测两个实体类型和全部适用正谓词；空关系集合表示无关系。模型不识别实体、不输出概念 ID；不报告端到端 NER 指标。数据生产者传入已冻结的 `integrated_prompt` v2 消息，本模块不自行改写提示词。

## A 与 B

A 为 Qwen3-8B 零样本，B 为每个 E/P 条件重新初始化的 QLoRA。两组拟使用相同 revision `b968826d9c46dd6066d109eabc6255188de91218`、tokenizer、非思考 chat template、NF4 四位 base、double quantisation、BF16 computation、greedy 单 beam 生成。A 也使用 NF4 是为了使 A/B 比较尽量隔离监督适配；历史 BF16 零样本结果不作为本轮 A 的正式结果。NF4 实际 GPU 能力及 bitsandbytes 尚需验证。

B 复用已有 rank=16、alpha=32、dropout=0.05、七组 projection target、learning rate=1e-4、一个 epoch、effective batch=16、seed=13、最终 checkpoint 选择及按样本等权 assistant-token loss。新数据协议为每个条件完整 train，不再使用历史一个 mixed-schema adapter。optimizer 改为 paged AdamW 8bit；该 CUDA 路径仅完成实现准备，未实测。TRL 不需要。

assistant 边界复用 `prepared_qwen.render_tokens` 的精确 prefix 验证；EOS 参与 loss，system/user/padding 为 -100。训练逐样本计算 selected-position causal loss，再等权累积，尾批按其实际样本数平均。为忠实复用已检查的 loss 合同，当前可执行实现仅接受 microbatch=1、accumulation=16；配置中的更大 microbatch 会明确拒绝，不能把配置值当作已实现的并行能力。上下文和输出限额均等待既有 profiling 实测，不截断或跳过超长样本。

## C

历史 BiomedBERT 使用 CLS relation-only softmax、gold-type context 和目标附近 <=512 context，不能直接用于当前联合任务。本实现保留已验证来源中的 base revision `e1354b7a3a09615f6aba48dfad4b7a613eef7062`、AdamW、learning rate=2e-5、10 epochs、effective batch=16、warmup=0.1、weight decay=0.01、gradient clip=1、dropout=0.1、seed=13。开发集按 positive-predicate micro-F1 选择，平分保留较早 epoch；BC8 和 BioRED test 不参与选择。

必要适配：完整原文按 tokenizer offset 对齐全部 A/B mentions；512-token 窗口（扣除特殊 token）覆盖全部 source token，重叠64。先平均同一 source token 的重复窗口表示，再按 mention 内 subword 均值、全部 mentions 等权均值构成 A/B 表示；全文 token 均值提供文档表示。共享 entity head 对两个 argument 分别作 CE，predicate head 对正谓词集合作 sigmoid BCE，固定 threshold=0.5，允许多标签；总 loss 为平均 argument CE 加平均 predicate BCE。所有 encoder/head 参数均训练。

这是适配联合任务所需的固定实现，而非架构搜索；未用测试表现决定结构。全部原文信息得到保留，但单窗口注意力范围仍为512，文档汇聚与 Qwen 全上下文注意力不同，不应解释成完全相同的计算上下文或孤立的架构因果效应。无 token 被截断，跨度无法对齐会明确失败。窗口数量及开销需要完整数据统计及独立 GPU 可行性验证。当前一次处理一个 window，保留计算图直到该 example 反向传播；长文显存未验收。

## 执行、恢复与输出

`run_condition` 通过共同数据加载器读取指定条件 train/dev/test/bc8。`train`、`evaluate` 和模型加载都要求来自 canonical ResourceLedger 已声明 allocation 上下文的实时 gate；没有准备阶段 CLI 执行开关。正式 launcher 仍须绑定批准、环境身份、资源预留、模型/数据校验值及 allocation。

每条件新载 base，输出目录绑定 condition、配置及数据身份。训练顺序由 seed/epoch/example ID 哈希确定，拒绝混合条件或 BC8 训练。只在完整 optimizer step 后保存：adapter 或完整 encoder/head、optimizer、scheduler、Python/NumPy/Torch/CUDA RNG、epoch/cursor/full horizon、order hash。保存先写独立临时目录，再原子发布，并附文件 checksum；恢复须显式指定已验收 checkpoint，校验完整身份和顺序。数值逐位复现还受 CUDA/量化 kernel 决定，CPU 元数据测试不证明 GPU exact resume。

推理按 request 原子持久化、完成项去重续跑；合法空预测和失败分别保存。未知标签、解析失败和输出限长保留状态，不从总体删除。OOM/基础设施错误记录后停止，不自动重试。B adapter inference 使用同一 NF4 base；C 读取开发集选择的完整 checkpoint。输出转成共同 entity types + relations 表示后交统一评估。

## 准备验收边界

本轮模型无关测试覆盖三组配置、NF4 对齐、实时 gate 必需、条件独立性、checkpoint 身份/文件变更、可恢复预测去重、确定顺序、禁止外部训练、完整窗口覆盖、跨度对齐、负例和多标签输出。不构造神经模型、不载权重、不分配 GPU。实际 bitsandbytes 导入/CUDA kernel、QLoRA adapter dtype、长期 checkpoint 恢复、BiomedBERT 新联合 head 的训练可行性和显存均等待单独执行验收。
