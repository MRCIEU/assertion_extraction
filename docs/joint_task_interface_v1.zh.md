# 联合任务接口 1.0.0

本规范属于 `joint-typing-relation/1.0.0`。它规定接口，不代表具体科学产物已验收，也不授予模型执行权限。所有真实数据、标签词表、资源统计、提示词、训练样例和预测记录仅写入获批外部存储。公共仓库只保存实现、规范和 synthetic 测试。

## 责任与兼容性

Stage 4A 负责最终实体 schema、主谓词层级、候选总体、BioRED/BC8、提示词、SFT 暴露安排及常规评价。4B 负责冻结本地模型/tokenizer/chat template 与环境；4C 负责分配验证、Slurm 和有界执行；4D 负责 token/工作量、事务式预算与会计；独立语义会话负责 finding 定位及三种评价。不得自动合并分支。新增可选字段可兼容；变更字段含义、标签映射、总体、提示词或训练采样须提高对应版本并重新计算内容身份。

生产者以 UTF-8 JSON/JSONL 写入临时目录，验证后原子发布完成清单。散列为 SHA-256；结构化身份采用 `joint_contract.canonical` 的排序键、无额外空白 JSON。文件校验值散列实际字节。大体积 JSONL 可采用确定性 gzip（mtime=0、无原始文件名），扩展名为 `.jsonl.gz`，manifest 的 `encoding=gzip-jsonl` 明确标记；hash 校验压缩文件，prompt identity 仍校验解压后的 canonical messages。外部路径通过参数传入；消费者不得猜测机器路径。未知 major 版本、缺少完成清单/校验值、未验收 schema 或总体不匹配须拒绝运行。

## 1. schema_manifest.json

字段：`interface_version`, `schema_id`, `acceptance_status`, `construction_split="train"`, `construction_population_sha256`, `resource_snapshots`（资源名、版本、文件 SHA）、`policy`, `implementation_sha256`, `levels`, `predicate_levels`, `predicate_source_sha256`, `notation_source_sha256`。

每个实体 level 包含 `level_id`（E0 起连续编号）、`role`、`categories`、`local_cut`。category 包含 `category_id`, `label`, `definition`, `native_parent`, `parent_id`（前一 global level；E0 为 null）、`membership_rule`, `exclusion_rule`, `residual`, `resource`, `resource_terms`, `training_support`。同层 label/ID 唯一；每个细标签恰有一个父标签；保留标签在相邻层可映射自身。E0 唯一输出 Entity，不报告有意义的 typing 准确率。

谓词 P0–P3 分别复用历史 P1–P4，positive label membership 原封不动。category 含 `label`, `definition`, `fine_members`；无关系为 []，不属于 positive vocabulary。生产者提供 fine→各层和细→粗确定映射。具体层数只由最终已验收 manifest 决定，消费者不可写死。

## 2. candidates.manifest.json 与 candidates.PRIVATE.jsonl

Manifest 含 `population_id`, `dataset_releases`, `source_files` SHA、`selection_policy`, `context_policy`, `ordering_policy`, `counts`, `exclusion_counts`, `split_overlap_validation`, `files`、`validation_status`。发布版本原生别名（例如 Organism → OrganismTaxon）须在 manifest 明确记录，原始文件保持不变。每个候选含 `candidate_id`, `dataset`, `split`, `document_id`, `entity_a_id`, `entity_b_id`, `native_a`, `native_b`, `mentions_a`, `mentions_b`, `source_text`, `source_sha256`, `gold_fine_relations`。mention 使用原始字符半开区间 `start,end` 及内部 mention identity；offset 相对于完整 title+separator+abstract。

主总体只含注释范围内可判定的不同实体无序对。范围外 pair 单独计数，不充当 negative。同一总体用于全部 E×P。A/B 按完整 mention offset 集合的字典序决定，与类型/ID/谓词无关；若任一目标的完整 mention offset 集合被文档内另一个可用概念共享，则记录目标不可区分并排除该候选；不仅排除两个目标彼此同 spans 的情形。上下文固定完整标题摘要，不按 schema 或 gold 截断。保留复合标识分解后的内部概念对应；重复 span 去重，多重和交叉 overlap 用交错无类型边界表示。源文本若冲突保留标记语法则拒绝准备并报告。

## 3. requests/<dataset>.<split>.jsonl

每行 `interface_version`, `request_id`（不透明 SHA）、`condition`（E/P 组合）、`schema_id`, `population_id`, `prompt_version`, `messages`, `prompt_sha256`。messages 恰有 system/user，由 `joint_contract.render_messages` 统一生成。user 是 JSON，只有当前完整 `entity_categories`, `predicate_categories` 以及 `source`。模型看不到候选 ID、原生类型、规范化标识、参考标签或账本。A/B markers 为 `<<A>>...<</A>>`, `<<B>>...<</B>>`。

4B 对该 messages 应用冻结的 Qwen chat template；固定并记录 `enable_thinking=false`，若实现不支持须显式失败。4B/4C 返回 tokenizer revision、文件 SHA、chat-template SHA、token IDs SHA 和实际长度。不把字符估计写成 tokenizer 结果。超长不得截断或静默丢弃，须作为同一总体中的明确失败状态，或在执行前提出共同上下文政策新版本。

## 4. training.manifest.json 与 training.examples.PRIVATE.jsonl

固定 seed=13，一个共享 mixed-schema adapter。训练只取 BioRED train，每个候选一次确定性条件分配；条件最大最小样例数相差不超过 1。不默认扩展成 train×matrix。Manifest 记录 `schema_id`, `population_id`, `seed`, `assignment_policy`, `conditions`, `condition_counts`, `label_exposure`, `unexposed_labels`, `presentations`, `repetitions`, `examples_sha256`。稀有类别未在某条件出现须公开于 BP1 报告，不能暗自复制样例。

样例字段由 `joint_contract.training_example` 产生；前两个 messages 与对应 inference 完全相同，唯一第三条 assistant 为合法 JSON target。`loss_policy=assistant_only_including_eos`。tokenizer 层必须提供 assistant mask；仅 assistant（含 EOS）、非 padding token 参与 causal next-token CE；system/user/padding 标签为 -100。不得以 pad token ID 判断 padding；不得截断 target。microbatch、序列上限、epochs/steps 由后续有界 smoke 确定。

## 5. 输出合同

仅 `{"entity_a_type":"LABEL","entity_b_type":"LABEL","relations":["LABEL"]}`。禁止额外键、重复键/关系、未知标签、markdown；两个 entity 字段必须存在，包括 negative。`joint_contract.parse_output` 区分 valid_positive、valid_negative、parse_failure、invalid_label_or_shape、incomplete_output、runtime_failure。失败没有合法 prediction，不得转成 []。

## 6. 评价总体与 convention

`evaluation.manifest.json` 固定 population SHA、全部 request IDs、条件、split 和金标准映射。缺失/失败输出仍在总体与 typing accuracy 分母中，正例计 FN；单独报告失败数。relation existence 与 positive predicate micro/macro-F1、strict typed assertion 分开。entity argument 曝露评价与 document-entity 聚合评价分开；聚合以 modal prediction、并列或全失败为 abstention，并报告跨 pair 一致率。E0 typing 为 null。common-space 只能沿已验证父映射折叠，不可把粗预测猜成细类。不得产生任意总分。

## 7. prediction_ledger.PRIVATE.jsonl

每条记录必须绑定 request_id、candidate_id、dataset/split、document/entity/mention identities、source_sha256、schema_id/E/P、definitions SHA、checkpoint revision/files SHA、adapter SHA（zero-shot=null）、learning setting、seed、prompt version/SHA、tokenizer/chat-template/token IDs SHA、decoding config SHA、gold/parsed/raw outputs、parsing/execution status、input/output token counts、resource_record_id。完整身份相同才可复用。token 或资源未知用 null 和 reason，不虚构。执行者回传实际 finish reason；length 限制为 incomplete。

内部候选与原始 offsets 支持独立语义会话建立 finding/assertion 对应，但 A 不实现语义打分。外部资源分类不等于 source assertion；不得给未经定位的文档关系赋 sentence certainty。

## 8. execution.required.json

非授权依赖声明：`enabled=false`, `approval_id=null`, `interface_version`, `expected_commit`, `schema_id`, `population_id`, `model_id="Qwen/Qwen3-8B"`, `model_revision`, `local_checkpoint`, `tokenizer_identity`, `adapter`, `conditions`, `split`, `request_file_sha256`, `training_manifest_sha256`, `seed=13`, `context_policy`, `precision="bf16"`, `quantisation=null`, `decoding`, `limits`, `output_root`。未知值为 null，执行者 fail closed。

4C/4D 的独立批准清单必须另外绑定账户、分区、GPU 类型/数量、allocation、walltime、请求/步骤/token上限、并发=1、预算 reservation、expiry 与输出路径。依赖声明不取代批准。当前会话绝不提交 GPU 或加载模型。

## 现有已完成工作的交接

本轮此前完成的只读 BP1 审计脚本为外部 `bp1_audit.py`，三个详细结果为 `machine_audit/scheduler.PRIVATE.json`, `owned_script_conventions.PRIVATE.json`, `environment_metadata.PRIVATE.json`，保留在同一 Stage 4A 外部 preparation 根目录。它们是历史时点的证据，不是执行批准或环境兼容性证明。4C/4B 可复用并按需刷新；本分支不重复实现 Slurm、预算或神经后端。

## 实现入口与集成验证

`python -m schema_study.joint_schema_build` 构造训练参照候选，`scripts/prepare_joint_task.py freeze|prepare` 发布冻结 schema 与数据，`scripts/evaluate_joint_task.py` 在固定条件下做 CPU 评价。通用模块 `closed_entity_schema`, `joint_contract`, `joint_preparation`, `joint_evaluation`, `joint_reporting` 不加载神经模型。`joint_contract.prediction_record` 校验 rendered prompt/reference 对应并绑定执行身份；4B/4C 提供实际 tokenizer/模型/adapter/decoding/resource 字段。4D 读取 task manifest、逐条件字符长度和实际样例数，再使用 4B tokenizer 做精确工作量计算。所有真实文件位置通过外部 manifest 传递，不能把本文的文件名当作完成状态。

`joint_validation.validate` 在 CPU 分配中逐条核对完整上下文、词表、gold 映射、prompt hash、SFT prefix、所有 E×P 总体与原始资源 SHA，并重新构造训练 local certificates 以验证确定性。`real_data_validation.json` 是真实产物校验结果；synthetic 测试结果不能替代它。执行消费者还需检查自己的分配、批准和预算合同。

提示词 `joint-canonical/1.1.0` 将所有类别共用的 frozen-singleton/residual 选择指令完整保留在 system 一次，类别列表仅移除该逐字重复后缀；没有删除类别、定义主体或 source。该版本替换本轮尚未执行模型的初始提示词。模型可见内容变化必须采用新 prompt hash，不得复用初始版本预测。
