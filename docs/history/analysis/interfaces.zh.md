# Stage 7A 可复现接口

所有入口均为 CPU 分析，不会导入神经模型、执行训练或下载资源。运行环境需兼容仓库的 Python 版本；绘图使用已安装 matplotlib/numpy；可选 certainty GLM 另需已安装 statsmodels。真实结果、研究配置和 manifest 必须写在获批 BP1 存储，不进入 Git 或 Mac。

```sh
PYTHONPATH=src python scripts/analysis/stage7_analysis.py matrix --output /approved/private/future_matrix.json
PYTHONPATH=src python scripts/analysis/stage7_analysis.py consolidate --input /approved/private/source_spec.json --output /approved/private/new_package
PYTHONPATH=src python scripts/analysis/stage7_analysis.py evaluate --input /approved/private/cell_bundle.json --output /approved/private/cell_analysis.json
PYTHONPATH=src python scripts/analysis/stage7_analysis.py plot --input /approved/private/figure_spec.json --output /approved/private/figures/name
PYTHONPATH=src python scripts/analysis/stage7_analysis.py synthetic-gallery --output /approved/synthetic/figures
PYTHONPATH=src python -m unittest discover -s tests -p 'test_scientific_analysis.py'
```

## Prediction contract

`cell_bundle` 包含 `references, predictions, candidates, schema, setting, expected_executions, run_state`，可选 `semantic_links`。前三项沿用已接受 JSONL 的记录结构，打包为数组；schema 沿用 schema manifest。一次只提交一个 dataset/split/E/P/setting；沿用原 ledger 的 biored/test 与 bc8/bc8 标识，不把外部测试用途改写为新的 split ID。`expected_executions` 按 request_id 保存完整预定 execution 字段；由于 token 输入 identity 与 resource record 可逐请求不同，不能用一个全局 execution 替代。尚无执行身份时只生成空矩阵，不制造“missing”预测。

绑定 request/candidate/document/entity、schema、population、prompt、嵌入 target 和 execution 身份；重复 retries 必须上游显式选择最终 ledger，接口不自动覆盖。`analysis_rows` 输出 dataset/split、E/P、setting、文档/候选/两实体 ID、native/gold refined/predicted labels、gold/predicted relations、解析/执行状态、reference/prediction/execution identity、semantic condition identity、source finding IDs、测量 availability 和 identities。没有语义数据为 null，不是测得零值。保留现有 semantic adapter 的逐 execution condition identity，统计分组另使用明确的科学条件字段。

`evaluate_cell` 委托 `joint_evaluation.evaluate`；typing strata 委托 `integrated_acceptance.typing_breakdown`。`mapped_cell` 委托 `joint_evaluation.common_space`，映射结果只作分析视图，不伪装为新的原始 ledger。`shared_targets` 验证共同目标。`document_metric_blocks` 要求每个 cell 的 run_state=complete，并对每个共享文档调用同一评分器，再由 `pooled_f1` 合并 TP/FP/FN。其他 aggregate score 可给 `paired_document_contrast` 提供其冻结聚合函数；不可用逐文档 F1 均值替代 pooled F1。

## Semantic contract

`semantic_links[request_id]` 绑定 `reference_identity, prediction_identity, correspondence_identity`，并含 `source_finding_ids, availability, measurement_identities`。absence 不表示 semantic negative。

`semantic_summary(rows, expected_finding_ids=..., role=...)` 一次只处理一个条件和 reference/prediction 角色。每个固定 finding 行含 `analysis_condition, dataset, split, population_id, schema_id, finding_id, role, measurement_identity, correspondence_identity, denominator, covered, assertion_exists, atom_judgments, availability, operational_residual_exclusions`，可选 `unlocalisable_positive`。原子使用冻结的 `atom_id, label`，标签 entailment/neutral/contradiction/null。分母与 covered 由已验收测量产生，不在分析层重新发明。

没有抽取的 finding 仍有一行；已知源分母时 covered=0，未知分母为 null。额外预测正例传 `additional_predicted_positives`，使用不同的稳定 finding/positive identity，进入全部预测 support，但不新增 reference coverage 分母。无法定位的预测正例保留 unlocalisable 标记和未知语义状态，不能从 support 报告消失。`coverage_summary` 与 `assertion_support` 是唯一测量聚合实现。空原子但存在 assertion 的未知分母会阻止产生虚假的完整总体 support。

## Certainty contract

`certainty_outcome_rows` 将完整候选的已绑定 correspondence 与现有评分器逐候选结果连接，输出三种 binary outcome；无定位也必须显式保留 unavailable 行。`certainty_population` 接受最终 correspondence 连接后的行，每个 candidate/setting 一行；包括 dataset、document_id、candidate_id、source_finding_id、correspondence_identity、condition、learning_setting、gold_positive、sentence_ids、localisation_status、certainty、truncated、existence_correct、predicate_correct、strict_correct。多个 finding 必须保留多行以触发不唯一排除，而非先挑选其中一个。成功与失败都必须保留；三个 binary outcome 按 gold positive 定义由已接受任务标签导出，不能把 parsing failure 当合法 negative。

函数返回原总体、eligible candidate 数和排除原因。`certainty_curves` 按固定 bins 输出描述数据；`fit_certainty_association` 仅显式调用才拟合一个语料，默认管线不会启动回归。样本不足或不可估计须保留状态，不以零系数替代。

## 来源复用与绘图

私有 source spec 的 `sources` 每项包含 `stage, role, root, manifest, manifest_sha256, files_key, commit, assets`。每个 asset 包含 manifest 中精确的 `key`、包内 `destination` 和可选 `use`。必需的 `use` 为 `current_schema` 与 `integrated_report`。所有文件逐个验证接受 manifest 中的 SHA256；输出目录不得已存在，避免覆盖历史成果。Stage3A manifest 的 key 包含 analysis_v4 前缀，其 root 应为父目录；其他来源按各自 manifest 的相对路径处理。

`plot` 读取预聚合 `rows` 和 `spec`。spec 指定 kind（heatmap/scatter/lines/bars）、x/y、title；heatmap 另含 value、x_order、y_order，difference=true 使用对称默认色域；bars 需 x_order；可选 group、axis labels。缺失 heatmap 显示灰色 NA，线图遇 null 断开，散点缺失数注记；不静默平均重复 cell。用户须先限定相同科学目标、语料/setting/role 或明确 group，不能把不同 label spaces 混为一个均值。输出 PNG/PDF。合成示例强制红色 SYNTHETIC 字样，独立存放，不进入真实表。

当前 hierarchy 与表示统计图直接复用 Stage4A 的八组 PNG/PDF；最终 package 内保存旧图逐字节哈希。Stage4I 已接受报告的第2、3节 Markdown 表按原单元格提取，保留 section 和源文件身份，不重新筛选候选或运行历史分析。当前 schema 的类别数和 local cuts 仅作读取呈现。CPU 测试证明接口与复用一致性，不证明尚未执行的神经结果。

已确认的报告格式缺陷：Stage4I 有相邻表格未留空行，以及 native_pair 单元格中未转义的竖线。读取器按表头与分隔行恢复表边界；只在已知原生类型或原报告显式 unavailable 分组之间无损恢复 native_pair 的字面竖线。派生 Markdown 对该竖线转义，CSV 保留原值，SOURCE_REUSE 记录修复；原报告和数值均不修改。
