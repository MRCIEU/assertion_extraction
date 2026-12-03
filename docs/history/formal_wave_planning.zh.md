# WP-F1P 正式波次与增量报告接口 v1

本包只做 model-free 规划。冻结科学来源为 `68be9fe34ca0849a1a2f4ad7bec7a492788eb9cd` 的 formal-three-groups/2.0.0，全部私有产物留 BP1。现有 WP-F0 作业、执行 checkout、canonical ResourceLedger、预算和并发均不修改。规划器没有 Slurm 提交或账本写入路径，所有工作包和 allocation proposal 都为 disabled。已有准备完成项不重做。

## 实际冻结输入与依赖

`python -m schema_study.execution.experiment_waves --formal-root ROOT --output NEW_DIRECTORY` 读取现有 formal_execution_handoff、完整72行矩阵、240条操作规格、配置、condition manifests、expected_workload 和 token_statistics，并校验引用与规范化身份。只读汇总/清单，不扫描 candidate/gold 内容，不运行评价，也不加载模型。

Wave1=三组 E2/P3，共3条件。Wave2=每组 E0/P3、E1/P3、E3/P3、E4/P3、E5/P3、E2/P0、E2/P1、E2/P2，共24新增条件。Wave3=剩余45条件。所有72条件、48独立训练保留；波次只控制调度优先级，不形成跨组 barrier。`ready_nodes(plan, completed, accepted_external)` 只投影依赖 readiness，不授予执行权。较短已就绪任务可推进，报告仍按预先冻结的比较解释；不以 held-out 表现调整优先级。

A 依赖资产/环境、NF4 inference acceptance、精确输入、正式预算和存储回执。B 还要求 QLoRA 与完整恢复验收、逐条件原始 base 初始化、完整固定训练、final checkpoint 验收、最终 dev 报告，再做 test/BC8。C 按既有十轮训练生命周期嵌入十次完整 dev 选择，以固定 micro-F1/较早 epoch 规则选择，之后验收 selected checkpoint、完整 final dev、test/BC8。epoch 节点是已有 training operation 的内部逻辑节点，不是新 Slurm job，也不改变训练器执行顺序。

模型间无 warm-start；C 不从另一粒度的权重继续训练。训练中断必须使用同条件、同数据顺序、同总 schedule 的 checkpoint/optimizer/scheduler/RNG/cursor。现有 `PredictionStore` 和 `snapshot_predictions` 负责推理提交/恢复，已接受的稳定请求不能重复生成；失败记录也不能隐式重跑。`formal_governance_v2` 仍负责执行身份/硬件/授权门禁，canonical ResourceLedger 仍是唯一资源控制器。

固定工作量：正式 test+BC8 共2,366,280 candidate-condition instances；B/C final dev 共288,336；C per-epoch dev 共1,441,680，另计且不与 final dev混淆。训练 B 共449,400 presentations、28,104更新；C 共4,494,000 presentations、281,040更新。encoder窗口 forward calls 使用每条件真实 `window_counts.total`，不是候选数；重叠窗口processed tokens也单列。

## 实测成本接入

`FORMAL_COST_INTERFACE.PRIVATE.json` 给出接口和每条件组件：training、epoch_development、final_development、biored/test、bc8/bc8、checkpoint_io。当前缺少实测时所有组件费用为 null；没有把未测值填0，也没有用旧BF16 WP2A外推NF4。

未来统一入口为 `integrate_cost_handoff(plan, bundle)`，命令行对应 `--measured-cost-handoff PRIVATE_JSON`，输出另一个 disabled cost/packing plan。`bundle.format=formal-measured-cost-handoff/1`，字段如下：

| 字段 | 约定 |
|---|---|
| matrix_sha256 | 当前冻结矩阵规范化digest |
| measurements | 以下测量适配记录列表；不得使用 synthetic、PENDING 或跨组记录 |
| runtime_bindings | 按 `A:inference`、`B:training`、`B:inference`、`C:training`、`C:inference` 索引的已验收 runtime 绑定 |
| scope_component_ids | 本次规划覆盖的完整组件ID；完整矩阵预测必须覆盖全部组件 |
| atomic_units | 原有科学/恢复单元的映射，unit_id、condition_id、mode、execution_identity、population_sha256、component_work；不得重新采样 |
| unit_estimates | unit_id→原子单元digest、测量证据hash、accepted_runtime、central/conservative时长和全部overhead |
| retention | 下述正式存储与保留回执 |
| allocation_limit_seconds | 实际允许的整分钟walltime上限，不是自动延长批准 |
| stop_margin_seconds | 显式停止/发布余量 |
| historical_gpu_seconds | 当时canonical账本的实际历史消耗，只读传入 |
| permitted_concurrency | 当时正式审批和机构共享限制允许的值；本接口不会修改现有并发 |
| queue_delay_seconds、efficiency | 可选、明确标为illustrative的排队/效率假设；未提供则现实完成时间为null |

测量适配记录须包含：现有 `formal-measurement-v1` profile、runtime_identity、scientific_configuration_sha256、model_revision、condition_ids、measured_condition_ids、rates。profile经现有 `validate_profile_measurement` 验证真实job、硬件验收、environment/effective-config/evidence身份，并与独立的runtime_bindings核对。不能用自报新的环境hash替代已验收绑定。WP-F0的load/step/runtime报告是证据源，须经验收形成此回执；profiling成功与正式训练完成严格分开。

`rates[component_kind][central|conservative]` 包含 `basis`、`seconds_per_unit`、`timing_scope=compute_only`。训练可按optimizer_steps或实际processed_input_tokens；C inference按encoder_window_calls或processed_input_tokens；A/B inference按候选数或输入token，但必须同时说明input_length_basis/output_length_basis。没有分离测得prefill/decode，就不能把aggregate generation time虚构为两种速度。其它条件须显式extrapolation_reason；完整配置、模型、学习组不同则拒绝复用。中心/保守情景均为测量驱动估算，不是整套正式工作量已实测。

`unit_estimates[id]` 的central/conservative都须给出 `work_seconds`、`load_seconds`、`checkpoint_read_seconds`、`checkpoint_write_seconds`、`publication_seconds`，有限、非负且保守值不低于中心值；`unit_sha256`匹配完整unit。component_work给出该原子单元对每个组件贡献的candidate_presentations、processed_input_tokens、optimizer_steps、encoder_window_calls和writes（适用字段），规划器核对作用域内的总量，防止漏算/重复。

`pack_allocations` 保留原子单元顺序与身份，兼容推理单元可以同allocation打包；只有同时具有相同 `model_reuse_evidence_sha256` 的已验收加载复用能力才按一次load计费。没有该证据时保守地逐单元计load，不能因为计划同allocation就假设现有每次evaluate都重载的入口自动复用了模型。不同adapter/model禁止共享加载身份。兼容硬件上的独立训练条件可以顺序打包，但每个条件单独付初始化成本并保留各自身份。超大单元显式标记需要原有checkpoint/request边界分段，绝不删除条件或拆散科学总体；后续绑定用已有work-unit编译器完成，不在此新建推理后端。

`resource_projection` 返回中心/保守GPU小时、按整分钟walltime取整后的maximum reservation、历史加新reservation的累计需求。并发1..permitted_concurrency给出理想完成下界；它不计跨条件依赖/排队，不能叫承诺结束时间。可选现实情景明确为假设。所有输出仍要求新正式资源审批，不能把现有21,600秒测试授权当作正式预算。

## 存储接口

`formal-retention-v1` 需要accepted、evidence_sha256、available_bytes、peak_required_bytes及三个true字段：preserve_selected_final、preserve_latest_and_previous_resume、preserve_predictions_and_provenance。峰值不应超过当时可用配额。实际存储工作包应考虑并发模型/checkpoint、暂存写入、原子替换、预测ledger和归档空间；这些数值不能仅从模型参数量推断为实测。

原准备包的全checkpoint保留估算约1.8TB，不能在当前1TiB软限额下宣称容量ready。规划接口接受未来正式保留策略，但不删除任何文件、不改变科学checkpoint选择、不授权清理历史资产。selected/final、可恢复的最新/前一状态和预测溯源必须保留。

## 四种报告状态与24小时快照

`reporting_snapshot(plan, receipts, checkpoints, elapsed_hours=24)` 可以随时调用，不启动定时器、不等待作业。技术进度中也可列出已经验收的单语料结果和预定比较。正式标记分别为technical_progress、wave1_native、wave12_axes、full_factorial。

上游execution acceptance产生的split receipt必须绑定condition、matrix、冻结configuration、candidate_count、population、evidence、正式purpose与非synthetic状态；缺失/运行失败不能成为complete_population。configuration_sha256在此摘要接口表示冻结计划配置；实际有效runtime配置在验收证据中另外绑定，不能误把prepared hardware_validated=false的配置当运行配置。B/C另绑定accepted selected checkpoint哈希与冻结选择规则。已执行的parse/schema错误仍是科学观察，不妨碍完整执行总体验收；不能把它改写成缺失，也不能修复后重生成。

进入实际 `formal_analysis_v2.generate_report` 时，正式test/BC8的摘要还必须提供 `result_sha256`，与传入的完整native评价JSON规范化digest匹配；只传一个complete标志而没有对应评价产物不能使报告标为已完成。dev及checkpoint回执由现有execution acceptance独立验收。

每次报告列出complete_conditions、complete_splits、accepted_checkpoints、missing、available/unavailable comparisons和结论边界；缺失指标为null。Wave1 matched state要求三组E2/P3的规定split完整；Wave1–2要求27条件完整；full factorial conventional state要求72条件与全部监督final dev完整。最终Project1报告还要求语义交付物。跨粒度比较必须进入合法common space，再调用现有paired document分析，不能以native F1直接作等价任务差值。预定比较和优先级不依据已见test/BC8表现修改。

C当前 `_encoder_dev_score` 只保留positive relation micro-F1选择分数，没有完整联合预测inventory/typing/assertion统计，因此不能复用为final dev报告。`reusable_development(receipt, expected)` 只在同condition/checkpoint/dataset/population/config/evaluation-contract全部匹配、完整joint metrics与prediction inventory已接受时允许复用。否则保留最终dev计算，不能偷减工作量。

## 语义后续接口

`SEMANTIC_FRAME.PRIVATE.json` 把预期科学槽位更新为72组条件，每个正式corpus固定其完整frame，总2,366,280 candidate-condition slots。已有 `integrated_semantics.expected_slot` 用完整execution identity隔离A/B/C、adapter、prompt/encoder contract；`prediction_adapter`、`evaluation_population`、atomic_pair_plan、coverage_summary继续复用，不另写神经评价器。

已接受的预测可以按固定source/finding身份增量完成localisation、atomic source decomposition、certainty、support/completeness、retained-information coverage和certainty-dependent analysis，但仍需对应semantic work-package执行许可。条件不全时positive union仅是provisional；`semantic_union_readiness` 只有同corpus全72条件完整接受才允许冻结最终observed-positive union。匹配抽样与source frame保持既有版本，不能根据早期模型输出改分母。

## 恢复与边界

BP1 `wp_f1p/RESUME_MANIFEST.PRIVATE.json` 记录本包源码、全部输入/输出哈希、测试、规范与后续接入步骤。旧准备报告中的全矩阵后才可interim的句子被本包显式替代，但历史文件原样保存。GPU/模型结果未产生；正式execution审批、model-specific hardware acceptance、实际runtime绑定和存储保留验收仍是启动依赖，不是待决定的新科学设计。
