# WP-SEM 私有来源审查界面

通用模块 `schema_study.semantic_review_ui` 在 BP1 将固定样本和已有解析结果生成一个离线 HTML。HTML、输入与导出的决定均含私有研究资料，只留获准存储；不进入 Git，不自动传回本机或对外服务。界面无联网请求、没有远程脚本，也不自动保存。标记和偏移以 Unicode 字符计数，处理非 BMP 字符时不把 JavaScript UTF-16 索引当原文偏移。

私有输入对象传给 `build_review_bundle`：

- `sample`：原 `source_QC_sample.PRIVATE.json`，不修改原协议、顺序或候选名单。
- `cases`：严格按 `sample.candidate_ids` 排列，每例为 `candidate_id, source_version, source_text, entities, localisation, decompositions`。仅允许另附 `synthetic`；不传组别、条件、预测或正确性。
- `entities`：定位请求原有的 `[{role, identity, mentions:[{start,end,text}]}]`，A/B 两项。
- `localisation`：既有 `parse_pair_localisation` 的输出；尚无结果时为 `null`，界面明确显示 pending。
- `decompositions`：本例属于预选 decomposition-review sample 的 `parse_atomic_recall` 输出列表，尚未生成时为空。
- `parsed_population`：可选、完整既有分解结果总体，仅用于绑定现有 QC population hash，不在页面重复显示整个总体。
- `preselected_decomposition_keys`：可选、既有预选最多40项；一旦设置必须与显示结果和总体逐项一致，不能在界面中补样。
- `source_availability_shortfall_reason`：预选数因来源不可用而不足时的既有说明，不据此无限扩样。

运行方式：在 BP1 的已有兼容 Python 环境执行 `python -m schema_study.semantics.semantic_review_ui --input <PRIVATE input JSON> --output <PRIVATE HTML>`。输出独占创建、权限0600；不会覆盖已有审查。通用函数 `write_private_review(bundle, path)` 可用于受控的准备工作流。

页面逐例展示全文与实体标记、精确引句/偏移、多句 finding、原子与来源、masked text 及 mention 对应。否定、认识限定、条件和归属通过原文与原子并排审查，并有明确检查项和备注；页面不凭词表假造语义标签。审阅者可导出草稿并在同一 bundle 导入继续。导出完整决定仍不等于接收：有 pending、结构不完整或未完成检查的项不能接受，不确定或拒绝需要理由。

接收桥接函数 `validate_review_decisions(bundle, decisions)` 重新验证 bundle、sample、source、population 和逐项决定，要求实际审阅者、source-only、完整检查及明确无系统性错误，再形成可传给原 `freeze_after_sampled_qc` 的收据。所有定位及预选分解均须可接受；存在不可判定或系统性错误时保留决定，停止冻结，报告有界修正/范围限制，不悄悄丢弃困难案例。未生成分解样本时只能准备页面，不能产生分母验收收据。

人工审查发生前 `human_review_completed=false`。既有自动验收的其他原子仍由原流程标记 `individually_human_reviewed=false`。未标注 predicted-positive 的后续最多10例、约50分钟扩展规则保持原样，本界面不自动构造或执行扩展。
