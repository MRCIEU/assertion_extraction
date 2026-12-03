# Stage 7A 统计分析方案 v1.0

状态：正式预测前冻结的分析准备；不是注册记录，也不是实验完成声明。版本 `stage7a-sap/1.0`。代码基线 `9628b3ebfd02000ca0fa5a542fb9a0f39caa29bc`。本分支不改变候选、schema、checkpoint、训练安排或语义测量定义。之后任何修改须说明日期、原因及是否接触过正式预测，并保留本版。

## 科学问题与证据边界

RQ1 描述粒度改变了哪些可编码区分；RQ2 比较固定候选上的联合实体类型和关系分类；RQ3 分别评价 linguistic certainty、semantic support、semantic completeness；RQ4 比较分类一致性与信息保留。研究不是模型排行榜。历史 given-type RE 仅供方法背景，不进入新任务的正式比较。

接受来源为 Stage 3A analysis_v4、Stage 3B analysis_03、Stage 4A final、Stage 4I final 和 Stage 4R final。完整绝对路径、接受 manifest SHA256、源文件 SHA256 和提交在 BP1 的 `SOURCE_REUSE.PRIVATE.json`；公开仓库不复制研究 manifest 或未发表数值。Stage 4A 是当前表示统计的来源；Stage 4I 补充候选保留和 residual 覆盖；Stage 4R 是冻结训练和工作量的来源。旧阶段执行阻碍不改写为科学失败，也不抹去原报告。

## 总体、分析单元和固定分母

正式矩阵为 E0–E5 × P0–P3 × zero_shot/mixed_schema_lora × BioRED test/BC8 test，共 96 格。开发集单独报告，不能并入最终估计。所有格保留同一语料内冻结的候选总体；执行失败、缺失、解析失败和不完整输出不能删除。`unexecuted` 的指标为 null；已授权执行后终止但仍缺失的输出可在明确终结 ledger 后按 missing abstention 评分。partial 格只作诊断，不进行正式比较。

原生类型、候选正负标签和 residual 分组都取 gold/reference，不能按预测是否正确重新分组。文档是重抽样和聚类单元；文档内全部候选、共享实体和两个学习设置一起保留。推断总体是有入选候选的文档；没有候选的文档在总体覆盖表报告，不伪造分类分母。训练只有一个 SFT seed，因此区间只涉及此已训练模型的文档抽样，不估计训练随机性。

## 主要与次要结局

主要常规结局是共同目标空间的 strict typed assertion micro-F1。使用 `joint_evaluation.evaluate` 原有集合定义：实体 a 类型、实体 b 类型及一个正谓词构成 assertion；多标签按集合计数。全部候选保留，invalid/missing 正 gold 计 FN；合法负例没有正 assertion。该 F1 本身不惩罚负例上的全部失败，因此必须同时报告有效输出率和失败分项。

次要结局：candidate-argument typing accuracy、macro-F1；document-entity typing accuracy、macro-F1；pair typing accuracy；within-entity prediction consistency；relation existence precision/recall/F1；predicate micro/macro-F1 和精确集合正确率；strict typed assertion precision/recall；invalid、不完整、runtime failure、missing 比例。macro-F1 同时报 all-permitted 和 gold-supported，不能静默切换。document-entity 使用原评分器的唯一众数规则，平票弃权；一致性只对出现多次的实体定义。E0 的所有类型分类结局为 N/A，不能视为完美分类；E0 的 relation/strict assertion 仍有其自身目标含义。pair typing correctness 不等于 strict assertion correctness。

语义主要报告 semantic support 与 overall retained-information coverage；conditional completeness 和 available-finding coverage 为必要伴随量，不能替代总体覆盖。linguistic certainty 是源句的独立测量维度，不与另两项合成总分。所有定义由 `semantic_evaluation` 冻结接口决定；不得把 entropy 当作 completeness。源命题分母未知时 overall coverage 为 null。预测缺失且已知源分母时保留零信息覆盖；reference assertion 也可能不完整，不是已证明的理论上界。

## 预定主要比较与多重性

下面每项按 BioRED、BC8 分别估计；差值方向均为左减右。

| 对比 | 左 | 右 | 共同评价目标 | 数量 |
|---|---|---|---|---|
| 学习设置 | E2/P3 SFT | E2/P3 zero-shot | E2/P3 | 2 |
| 实体细化 | E5/P3 | E2/P3 | E2/P3，细标签下映射 | 4（两个设置×两个语料） |
| 谓词细化 | E2/P3 | E2/P0 | E2/P0，正谓词去重 | 4（两个设置×两个语料） |

上述十个 strict typed assertion micro-F1 对比组成一个主要检验 family，双侧 α=.05，Holm step-down 控制 family-wise error。缺少任何预定对比时保留完整 family，不缩小检验集；报告已有估计和“family incomplete”，不下 family 校正显著性结论。精确对比 ID 由 `primary_comparisons()` 生成。

源标签空间各自的 E×P 指标用于描述任务表现；不能把不同分类目标的原始 F1 差直接解释为能力差。共同空间先同时映射 gold 和 prediction；E≥E2 可映射至六原生类型，E0/E1 不能逆推 native 类型。只允许细到粗，映射后的多正标签用集合去重。比较前须验证语料、split、文档、候选、实体身份、冻结 population 和映射后的 gold/目标完全一致，不能静默取交集。

## 估计方法与交互

每个主要差值进行 10,000 次按文档有放回配对 bootstrap，固定 seed=73001，输出 percentile 95% pointwise CI。每次合并样本文档的 TP/FP/FN 后算 F1，不平均文档 F1。所有候选与条件共享相同文档抽样索引。宏 F1 或语义 aggregate score 的重抽样也必须重新聚合其冻结充分统计，不能对显示用的舍入值重抽样。未定义 replicate 不删除以获得有利区间，返回不可估计并说明分母问题。

主要 p 值使用 10,000 次双侧配对文档块条件标签交换，Monte Carlo `(extreme+1)/(draws+1)`，同一 seed。其零假设依赖文档内两条件标签的可交换性，是关联性比较，不是训练或粒度的随机化因果实验。pointwise CI 不声称同时覆盖，也不与 Holm 检验必然一致。文档 bootstrap 的 NLP 方法背景见 [Koehn 2004](https://aclanthology.org/W04-3250/)；这里使用文档而非句子作为重抽样单元。

次要交互只预定八项：每语料×每设置的 `(E5−E2) at P3 − (E5−E2) at P0`，四个条件全部映射到 E2/P0（4）；每语料的 setting×entity 差中差，目标 E2/P3（2）；每语料的 setting×predicate 差中差，目标 E2/P0（2）。E、P 是 categorical factors；这些是指定端点的有限对比，不是等距趋势或每升一级的线性效应。一次 bootstrap 同时重抽样全部四格。八项只报告估计及 pointwise 区间，不追加显著性筛选；如果之后需要正式检验，须在预测前另行修订协议，不能临时扩展主要 family。

其余 E×P 轨迹、各原生类型、gold residual/non-residual、positive/negative、BioRED/BC8 均为预定描述性分层。保留空层 N/A 和分母；不能把没有训练曝光的类型解释为已测得零性能。外部语料单独估计，不将两个语料视为可交换文档混合重抽样。有限主比较之外，不自动拟合 96 个回归或穷举所有两两检验。

## 语义与综合分析

以最终 accepted finding correspondence、reference identity、prediction identity、sentence/atom measurement identity 连接，不能靠文本相似或候选顺序猜配对。source finding 可能跨多个句子；保留这些链接。三个测量各自记录 availability、protocol/cache identity、排除原因及支持/中立/反驳/未知命题数。reference 和 prediction 分开汇总；不能用 reference 标签保证预测得到支持。

语义默认评价冻结 eligible findings 的全体；若预算需要抽样，在查看任何条件表现前以固定人口身份、seed 和稳定文档哈希选文档，完整保留所选文档中的 findings。样本大小、样本身份和 coverage 随批准后的语义执行 manifest 固定。各条件使用同一源样本；不能按成功解析或预测正例选择完整性分母。额外预测正例的 support 另纳入预测 support 总体，包括 unsupported/unlocalisable，不丢弃；它们不凭空扩充 reference finding 完整性分母。operational residual 分类不是生物学谓词，从语义命题构建中按已接受规则排除，并报告数量。

预定语义比较为每语料 E2/P3 的 SFT−zero-shot support 和 overall coverage（共四项），只作配对文档 bootstrap 的描述性区间。无需加入主要常规检验 family；不输出未预定的语义显著性声明。conditional support/completeness 及总体 coverage 同时呈现，以防仅对成功抽取子集的质量作有利解释。测量或分母尚未验收时明确 unavailable，不生成替代分数。

综合图按同一候选/语义样本连接：reference 与 prediction completeness；分类正确与支持/中立/反驳分布；共同空间 F1 差与信息保留差；setting 对 support/completeness 的改变；coverage 与条件质量；两个语料的方向一致性。每个散点写明目标空间和分母；不能把 96 个条件当独立样本进行普通相关显著性检验。reference–prediction 差是描述性差，不是可识别的因果分解。entropy 衡量标签分布，不衡量原文所表达或保留的全部意义。

## 源语言确定性与抽取选择

主分析限 E2/P3、gold positive、一个候选唯一对应一个 accepted finding、finding 明确定位到一个源句、句子未被模型截断、原始 certainty 分数有限且位于冻结标注量尺 1–6 的子集。原始超界值保留在测量库并报告排除数，不裁剪。两设置保留同一源句分数；多个句子不取平均、最小或最大代替 finding certainty。必须按语料报告全体 positive 候选数、eligible 数、排除原因、类型与 residual 构成，解释局部化可能带来的选择限制。不同 findings/句子/候选同属文档时依赖仍由文档聚类处理。

固定 certainty bins 为 [1,2)、[2,3)、[3,4)、[4,5)、[5,6]，绘制 existence recall、精确 predicate-set correctness、strict typed assertion correctness 曲线；后两项在 gold positive 候选上的定义是整个集合/类型均正确，失败为零，不是逐谓词 micro recall。

有限回归：每语料仅拟合一次 binomial-logit GLM，结局为该子集 strict correctness，协变量为中心化 sentence certainty（减3.5）、学习设置、certainty×setting；文档 cluster-robust covariance，有限样本修正。回归不将 E/P 当连续数值，也不声称 certainty 因果作用。至少30个文档且结局有变异；分离、秩不足、不收敛或不可用协方差时标记不可估计，不自动更换模型。报告系数 log-odds 与 pointwise CI，不增加主检验 family。线性 certainty 假设通过固定分箱描述图显示其局限，不事后选择曲线形式。实现需已有 statsmodels/numpy，参见 [GLM.fit](https://www.statsmodels.org/stable/generated/statsmodels.genmod.generalized_linear_model.GLM.fit.html)。Holm 方法参考 [multipletests 文档](https://www.statsmodels.org/devel/generated/statsmodels.stats.multitest.multipletests.html)。

## 图表和输出结构

| 结果节 | 当前证据/未来输入 | 图表 |
|---|---|---|
| Representation characteristics | 已接受 Stage4A/4I；Stage3A/3B 只作来源背景 | 最终 hierarchy、counts/cuts、双权重 entropy/effective K、增量、水平 coverage、support/sparsity、资源 coverage、native exposure、保留与 residual |
| Conventional extraction | 96 格 prediction ledger，保持 N/A | E×P heatmap、setting difference、common-space、失败率及分母表 |
| Semantic fidelity | reference/prediction 原子测量、availability | support 与 completeness 分开；conditional 与 overall 并列 |
| Epistemic selection | final finding correspondence + sentence certainty | 固定分箱 recall、coverage 表、有限聚类回归 |
| Integrated/external corpus | 匹配结果身份、相同目标 | F1–completeness、reference–prediction、BioRED/BC8 对照 |

复用已接受图像的原始字节和 provenance；只有呈现所必需的附加图才从已有 aggregate 表生成。预测依赖图只有标记 SYNTHETIC 的测试示例。不得将这些示例或尚未执行的零值加入真实研究表。

## 已知限制与经验依赖

构造 schema 有六个原生类型，但主要训练候选只暴露其中四个；不同类型细化深度不均。外部概念分类不是文本表达证据。资源覆盖、操作性 residual、语料内覆盖、外部词汇可迁移性和训练曝光是不同概念。BC8 在细化层级的 residual 覆盖高于 BioRED；BioRED test 的 Gene–Gene 正关系保留尤其减少。它们是描述性覆盖限制，不是模型性能差，也不能反向修改冻结 schema/候选。

尚需正式预测及其 execution identities、最终语义 finding correspondence、受批准的句子/NLI/原子分解测量、语义采样或全体评价 manifest。准备代码与合成回归测试不验证神经测量的科学有效性。此次不提交 GPU、不加载神经模型、不下载权重。
