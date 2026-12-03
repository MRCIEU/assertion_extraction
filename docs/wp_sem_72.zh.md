# WP-SEM：三组正式研究的语义与认识论操作合同

本工作包继续语义基线 `296196b15252d058359e6df77ba300b7fccd65f9`，绑定正式三组准备 `68be9fe34ca0849a1a2f4ad7bec7a492788eb9cd`。实际研究文本、作者许可记录、资产、审批、来源审查页面、推理输出及作业恢复记录仅保存在批准的研究存储；本文件不包含这些私有记录。

## 72 条件与共享来源

A 为 Qwen3-8B NF4 zero-shot，B 为各条件独立 QLoRA，C 为各条件独立 BiomedBERT full fine-tuning；每组同一 24 个 E/P 单元。`semantic_formal72.bind_formal_matrix` 绑定正式矩阵原始解码内容哈希，检查完整笛卡尔积、模型 revision、学习策略、schema、协议和数据版本。正式预测先由既有 formal evaluator 规范化，再进入语义 occurrence 接口；每条保留实际模型、adapter/checkpoint、配置和执行身份，缺失执行不伪造负预测。

定位、来源 finding、来源原子和句子 certainty 不依赖 A/B/C 或 E/P。在科学内容及完整 evaluator identity 相同时，继续通过既有 SQLite `MeasurementCache` 共享测量，保留各条件科学 occurrence 链接。方向相反的 NLI 请求不可合并。正式 prediction 内容尚不存在时，unique proposition/NLI 请求数、真实 tokens 与总成本保持未知。

既有参考样本名单、分层、纳入概率、权重和文档聚类原样绑定新矩阵，不重新抽样。旧48接口作为历史版本保留；新增72接口要求完整预声明 slot 集，允许 provisional 增量处理，但不能把未完成矩阵称为最终 observed-positive union。失败/缺失 slot 保留未知；最多每 corpus 250 个未标注 observed-positive 的原抽样规则不改变。

## Certainty 独立执行路线

研究者确认的作者学术使用许可应保存为私有确认记录，不虚构作者逐字原文，不外推为开放再分发许可。仅使用原固定 sentence-level checkpoint 和原五文件 allowlist；不用 aspect 模型。模型获取与包安装分别审批，优先复用已经验证兼容的 CPU 环境；GPU-enabled Torch 的 CPU 路径不分配或初始化 CUDA。

保持 `certainty_encoding` 和 `run_encoder_cpu` 的原60-token截断、右补齐、无 attention mask、raw regression scalar、1–6量纲及不裁剪行为。保存原完整长度、截断标记、token编码身份、模型与tokenizer哈希、加载/执行耗时和内存。certainty不是事实为真的概率，否定句不应因表达否定而被强制赋低 certainty。

原八个 synthetic 案例不变。持久流程运行前固定检查：安全加载和编码一致、每例单一有限 raw 输出、不裁剪、不改变量纲；direct 的 certainty 应高于 hedged 与 uncertain，作为小型预定义应用对照，不设置目标分数、不拟合差值阈值。其余类别作诊断；长句保留截断状态，不假装测试到了被截断的末尾否定。关键失败停止库存执行，八例通过不证明一般生物医学效度。

仅在一次完整批准明确覆盖 conditional sanity→inventory 时，才允许自动衔接原11,071去重输入和11,103 occurrence。工作包上限32 CPU-core-hours；实现采用最多一个实际运行CPU作业、2 CPU/16 GiB，sanity最多20分钟，后续各波不超过该CPU分区1小时上限，按实测吞吐和加载成本选定工作量/时间。每次分配含失败均记账，先保守预留再提交，不以失败释放预算；无GPU fallback、无自动不变重试。每个输入保存 measured 或明确 pending/unavailable/failure，恢复只读取已有结果，不默默重新测量。

研究者批准具体包后可自主完成派生清单和串行提交，不要求每个派生身份另行确认。每次提交核实 scheduler 接受和可得启动证据，形成 `SUBMISSION_HANDOFF.PRIVATE.md` / `RESUME_MANIFEST.PRIVATE.json` 后脱离；研究者要求恢复时再结算实际资源并判定接收。未提交的阶段不得伪造 job ID。

## 支持与完整性路线

原 RoBERTa sanity 的输入、概率、标签、解释规则和失败决定保持冻结，不能作为正式 evaluator 继续计分。只沿用已评审的原 MultiVerS SciFact 候选，不扩大搜索。权重许可、版本、所需资产、安全 `.ckpt` 加载和原生决策等价未明确前不获取或执行；代码 MIT 不替代外部分发权重许可。原22对提案保持不变，单独2CPU/16GiB/30分钟审批不由 certainty 预算继承。

支持仍是来源 finding→断言 proposition；完整性仍是断言→固定来源 atom。类别和关系支持分别报告。合法 finer→coarser 继承、残余排除、实体遮蔽主视图（以有效性验收为前提）和 named recoverability 诊断保持分离；实体名携带的外部知识不自动计显式类别信息。

若单一候选无法合法安全使用或应用检查失败，结束自动替代尝试。研究者需选择受限语义分析或另行提出有依据的方法决策；未测支持/recall记 unavailable，不填0。已知来源分母且明确无断言时，断言级 support 未定义、总体保留量为0；来源或 evaluator 判断未知时保留 unavailable及适用界限。

## Source-only 处理配置与人工质控

source-processing 配置继续使用固定 Qwen3-8B **base BF16、无量化、无 adapter、transformers、greedy、thinking=false**，保持原 `pair-localisation/1` 与 `atomic-recall-application/1` 及8个 train/dev定位、4个synthetic分解输入。正式抽取采用NF4不构成语义来源处理也改NF4的理由；保持来源处理配置稳定，避免把量化变化混入固定分母。若后续硬件证据要求改变精度/后端，须明确记录新语义配置并重验，不能静默替换。

只复用现有 canonical GPU resource system；语义阶段没有继承 Qwen硬件验证授权。未获具体语义GPU envelope与并发位置前，保存禁用的精确请求、tokens、资源任务和环境候选，不提交。通过 tokenizer/API 检查不等于已加载或验收神经模型。

定位输入白名单为原 title/abstract、目标实体及精确 mention、来源身份；不含正式预测、组、E/P或正确性。分解只看来源 finding，保留否定、认识限定、条件和归属，不由被评估断言决定分母。保持多finding、多句、ambiguous/unavailable/incomplete，不把共现叫关系证据。

`semantic_review_ui` 在BP1生成单文件、无网络的私有HTML：展示固定40例原文、实体标记、引句与偏移、定位状态、原子、限定语与遮蔽对应，支持结构化人工决定与草稿导入/导出。未产生的定位/原子显示pending，不自动补造。最多40组分解、既有未标注positive有界扩展均保留；没有真实reviewer决定不得生成验收收据或声称人工review完成。详见[来源审查界面](semantic_source_review_interface.zh.md)。

## 统计与实际接收

`semantic_analysis72` 提供分corpus、含π权重的HT/Hájek估计、availability/unknown bounds、residual分层、配对整文档重采样，以及单句finding的certainty–recall GLM。层级对照复用被接受Stage7的真实层级投影检查；不将层级编号当等距数值。跨模型差异是描述性比较，不是架构独立因果效应；reference与prediction比较也不是因果分解。

GLM必须在已有兼容环境中完成实际synthetic拟合，明确区别于只有函数/测试准备。原示例包含48个文档、72条件，使用明确文档聚类sandwich协方差。它只验证拟合路径，不生成科学结果。主certainty分析仅用accepted single-sentence finding；多句不给未指定聚合值，报告选择和可用性限制。详见[三组语义统计接口](semantic_analysis72.zh.md)。

工作包私有接收记录分别报告 certainty许可/资产、sanity、库存、NLI候选、来源GPU处理、人工QC、72接口、统计抽样、实际CPU/GPU及真实剩余阻碍。一条路线受阻不能抹掉另一条路线的完成状态。
