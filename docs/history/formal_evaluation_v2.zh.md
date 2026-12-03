# 正式三组实验的统一评价与阶段报告

本实现属于本次正式准备工作包；不会加载神经模型、调用 GPU、修改资源账本或提交作业。研究记录、逐文档统计和真实报告在 BP1 的独立准备/正式输出目录生成，不进入代码仓库。

## 共同任务与计分

三组共用 `formal_evaluation_v2.evaluate_bundle`，直接读取 `formal_package_v2.iter_examples` 的冻结数据视图。每条 gold 包含稳定 example/candidate/document identity 和 `target`；模型预测只需回传相同 example/condition identity、状态，以及 `entity_a_type`、`entity_b_type`、正关系集合。A/B 的 JSON 字符串和 C 的分类头结果经过同一 validator。`read_predictions` 支持 JSONL 或模型实现的逐样本原子 JSON 目录，只跳过已知 `identity.json`。

本研究给定候选实体对及其无类型 mention 边界，预测实体类型与关系。因此报告实体分类、关系检测、谓词分类和严格 typed assertion，不报告 NER、实体链接、候选检出或无条件 end-to-end NER/RE 指标。E0 的唯一 Entity 类型不作有意义的 typing 评价。原生 BioRED 关系按已验收无向约定处理；明确反转 endpoint identity 的外部记录交换两个类型字段后规范化，而固定 A/B 上的错误类型赋值仍是错误。

指标：micro P/R/F1；谓词和实体分类的每类 support/P/R/F1；所有允许类别和 gold-supported 类别两种 macro P/R/F1；argument typing accuracy；document-entity majority vote（并列为 abstention）；严格 typed assertion micro P/R/F1；联合完全匹配率；实体跨候选一致率。类别 support 为零不会虚构可评估证据；macro 的零分与空总体约定在结果结构中明确保留。

固定 gold population 决定分母。missing、运行失败、截断、解析失败、未知标签、重复关系和 schema 错误均作为 abstention，gold 正例计 FN。合法 `relations=[]` 单独记为 valid negative，不给 missing 输出 true-negative credit。同一 example 多次输出整条记为 duplicate abstention，不能择优保留第一条或最后一条。额外 example 和 malformed record 记录并阻止完整性验收。每个结果包含 schema/gold/prediction 哈希、状态计数、错误分解和用于 document bootstrap 的 private sufficient statistics。

## 粒度投影

`projection_maps` 沿冻结实体 category 的 parent_id 和谓词 fine_members 集合建立确定映射，不从标签编号假定距离。只允许细到粗或完全等价的映射；缺失父节点、非分区词表、不同 native population 和不可比较分支均拒绝投影。gold 与 prediction 同时投影，关系折叠后去重，空正关系集合保持为空。A/B identity 和固定评估总体不变。

Native 表展示原目标定义的结果；共同空间表展示合法投影结果。不能直接把不同 native label definitions 的 F1 当作同一任务的差值。

## 配对统计与解释边界

`formal_analysis_v2.paired_difference` 对完整文档同步重采样，每次从 tp/fp/fn 重算 micro F1。默认 2,000 次、bootstrap seed=13、percentile 95% CI。相同文档中的全部候选一起抽样。默认要求完全相同的文档及候选 identity；显式 `common_complete_documents` 仅保留候选完全一致的整篇共同文档，同时报告各条件排除文档数。不会暗自对 assertion 求交或把 assertion 当独立样本。

`granularity_interaction` 计算四个共同空间单元的差中差。`analyse_common_effects` 对冻结层级相邻合法 cut、固定另一轴的比较、四格交互、A→B 与 B→C 对比自动生成已可计算或缺失状态。实体/谓词标识符不作为连续等距变量。结构 specificity 表保存实体类别、残余与 support，并给出谓词分区的 uniform-native-label specificity 描述；它不等于生物学真实性或经验信息量。

BC8 与 BioRED 不共享文档，跨数据集差值只作描述性 generalisation gap，不冒充配对文档效果。测试集 bootstrap 不估计单一训练种子的随机性；跨 Qwen/BiomedBERT 差异不分离架构的因果效应。输出不提供未经调整的确认性显著性宣称；多重比较未校正，CI 为描述性配对不确定性。

## 可执行报告

`generate_report(matrix, evaluations, schema, output, ...)` 生成十个正式章节对应的 JSON、CSV、独立 SVG，以及 per-class、specificity 和中文报告结构。章节覆盖数据统计、A/B/C 完整结果、共同空间、跨数据集、粒度交互、错误分解、实际资源消耗、完整性与有效性。无真实结果时显示 awaiting formal results，不生成性能值或结论。`resource_records` 必须有实际 accounting_unit 与来源，不把 MIG-instance 时间私自折算成 physical GPU 时间。

正式结果进入报告须有 `accepted=true`、`synthetic=false`，并关联 `formal_result_provenance`：purpose=`formal_execution`，protocol_sha256、dataset_sha256、execution_receipt_sha256。正式 execution acceptance 负责验证这些回执的内容及授权；报告端再核对协议、schema、group/condition 和粒度绑定。Profiling 或历史记录不能充当正式结果。

WP-F1P 明确取代旧版“所有72条件完成后才允许科学阶段报告”的限制。`formal_wave_planning.reporting_snapshot` 分别给出技术进度、Wave1 matched native-schema、Wave1–2 main axes、full factorial 四个状态。完整三组矩阵始终保留；单个已完成 corpus 可展示其已验收结果和已具备的预定配对，不能称为完整 matched 双语料波次。B/C 还要求 accepted selected checkpoint 和完整 final dev 报告；C 十轮开发选择另计。使用 `generate_report(..., planning_plan=..., reporting_receipts=..., checkpoint_receipts=...)` 生成范围明确的阶段报告；完整 Project1 报告仍要求全部 prescribed evaluations 与语义交付物。24小时只是生成进度快照的时间点，不承诺完成条件数，也不创建后台自动任务。完整接口见 `formal_wave_planning.zh.md`。

`execution_complete` 与 `complete_and_valid` 分开：前者要求每个预期样本恰有一条可识别结果，且没有额外/畸形记录、重复、身份错配、missing 或运行失败；已执行生成产生的解析错误、schema 错误和长度终止属于科学观察结果，保留在分母并计入 `model_invalid_fraction`，不会阻止已完整执行实验的阶段报告。后者仅表示模型输出全部合法，是输出质量诊断而非报告完成门槛。运行中断不得伪装为长度终止；执行器须使用 runtime_failure/execution_failure。

合成测试必须声明 synthetic 并输出到名字含 synthetic 的路径；即使全部合成结果完整，interim_scientific_report_complete 仍为 false。空白或缺失结果为 null，不填 0。

常用入口：

```text
python -m schema_study.extraction_evaluation.joint_scoring --bundle DATA_MANIFEST --condition CONDITION_JSON --split biored/test --predictions ATOMIC_OUTPUT_DIRECTORY --output PRIVATE_EVALUATION_JSON
python -m schema_study.extraction_evaluation.joint_scoring --bundle DATA_MANIFEST --condition CONDITION_JSON --split bc8/bc8 --predictions ATOMIC_OUTPUT_DIRECTORY --common-level E0 P0 --output PRIVATE_COMMON_EVALUATION_JSON
python -m schema_study.analysis.condition_comparisons --matrix MATRIX_JSONL --evaluations ACCEPTED_RESULT_PATHS_JSON --schema SCHEMA_JSON --output NEW_REPORT_DIRECTORY
```

大规模实际评价/bootstrap 在适当 CPU 分配中运行。准备阶段仅执行 deterministic synthetic CPU fixtures；通过这些测试不意味着真实模型输出、GPU 训练或正式科学结果已验收。
