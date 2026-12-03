# WP-SEM：72 条件语义统计接口

本接口不运行评价器，不读取正式研究结果。沿用 Stage 7 的文档级配对原则，A/B/C 分别为 NF4 zero-shot Qwen、独立 QLoRA Qwen、独立全监督 BiomedBERT。跨组差异是描述性比较，不能解释为架构的独立因果作用；参考与预测比较也不是因果分解。

`semantic_analysis72` 接收固定 finding occurrence × condition 记录。`occurrence_id` 是来源 finding/分母的科学身份，不是每次执行的 prediction occurrence。`condition_id` 固定为 `formal-v2.{A|B|C}.{entity_level}.{predicate_level}`；行中保留 corpus、document、原分层/纳入概率和 source reference hash。来源分母、π 和 source identity 跨条件必须相同。实际预测连接另保留模型、adapter、执行身份；重复执行不能增加科学样本数。

`weighted_semantic_estimates` 按 corpus/condition 输出 inverse-inclusion Horvitz–Thompson 总量和 Hájek 比率，另列 residual/non-residual。类别支持与关系支持分别报告，不造 composite。分层抽样保留原 π；不能用普通样本均值冒充总体估计。

存在断言时才定义 assertion-level support；明确没有断言且分母已知时，总体 retained-information coverage 计 0。执行缺失不等于断言缺席。判断未知保留 unavailable：已知 source atoms 的 coverage 下界为已确认保留量/已知分母，上界再加入判断未知的 atoms；来源分母本身未知时，不声称得到完整总体的数值界。条件 completeness 只在断言存在且来源与判断可用的子集计算，同时报告其分母和 availability。实体/关系支持的 available 权重分别保留，避免把不同可用性误认为相同估计总体。所有非空测量值要求 accepted evaluator 和 measurement identity；这些程序检查不代替私有验收收据。

`paired_semantic_contrast` 对齐完整文档中的相同来源 occurrence，再整文档重抽样，每次重新计算加权比率。默认 exact population；若明确选择 `common_complete_documents`，一个文档有任何 occurrence 不匹配便排除整个文档并报告排除数，不暗中取候选交集。任一正式比较量 unavailable，不生成伪差值。bootstrap 区间是给定固定抽样、单次拟合模型的描述性文档不确定性，不代表训练种子不确定性，也不是精确分层有限总体抽样方差。最终总体估计仍受 72-slot 完整 frame 及私有 measurement readiness 门槛约束；不能用本函数把 provisional union 变成完整总体。

真正层级对比通过 `stage7_hierarchy_contract(schema)` 调用接受的 `formal_analysis_v2.hierarchy_edges` 和其 projection 检查，再传给对比函数。该 Stage 7 模块不在早期语义分支中，接口采用 lazy import，须由已接受的正式分析代码提供；不复制另一套 schema，不凭 E/P 名称推断等距离，也不把 synthetic edge 当真实层级验证。受控 coarse→fine 对比保持另一个轴和模型组相同。

`fit_certainty_recall_glm` 仅处理已接受的单句 finding 子集，certainty 原值不裁剪，包括可能超出 1–6 的值。多句/未接受来源、缺失 certainty、执行未知分别计数，不使用未声明聚合。每个来源的 72 个 slot 必须显式存在，失败执行记 unavailable；全部三组共享同一 24-cell 矩阵。拟合按 corpus 分开，使用二项 GLM：`extracted ~ certainty * C(group) + C(entity_level) + C(predicate_level)`。实体/谓词层级为类别变量；不假设等距。

纳入概率倒数作为 estimating-equation 权重；方差显式按文档合并 weighted binomial scores，用 sandwich 和 CR1 修正计算，避免把加权行当独立重复。报告所用库版本、收敛、系数、文档聚类 covariance 和 standard errors。不使用默认 GLM 标准误冒充文档聚类结果。这是来源可用性与实测执行条件下的 certainty-dependent extraction-recall 关联，不是 certainty 评价器训练/校准、临床有效性或因果效应；cluster-robust 方差亦不宣称完整复杂调查设计推断。

`synthetic_glm_verification()` 用固定种子生成 48 个 synthetic 文档 ×72 条件、3,456 行，实际调用既有 numpy/pandas/statsmodels 完成拟合与 cluster sandwich 核验。数据含非分离二元结果、不同 π 和超 6 原始 certainty；只验证统计实现，不产生正式科学结论。若统计包不存在，报告依赖不可用并检查既有环境，不安装依赖栈。实际执行状态以 BP1 的私有验收收据为准。
