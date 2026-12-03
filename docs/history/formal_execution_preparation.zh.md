# Stage 5A：正式实验执行准备

本分支从 `9628b3ebfd02000ca0fa5a542fb9a0f39caa29bc` 独立开发。Stage 4S 负责真实 GPU 功能验收，Stage 4P 负责效率和缓存；本阶段不提交 GPU、不加载神经模型、不下载权重。准备产物可以进入实测成本规划，**不构成正式执行或预算批准**。

## 已固定的科学协议

Qwen3-8B，revision `b968826d9c46dd6066d109eabc6255188de91218`；seed 13；zero-shot 与一个共享 LoRA；E0–E5 × P0–P3 共 24 条件；`joint-inferable/2.0.0`；冻结 BioRED/BC8 总体。没有 few-shot、DrugProt、新模型、新 seed 或额外 epoch。生产者的旧 commit 与未来执行 commit 分别绑定，不能通过改写冻结清单来隐藏代码变化。

用户已在本次会话明确确认**政策 A**：完整日程完成后的第 1,171 步 checkpoint 是主结果；开发集指标仅诊断，不选 checkpoint、不提前停止，也不因监测结果补充训练。

政策 B 仅保留为未采用的对照方案：如果将来明确改约，可预先定义 250、500、750、1,171 步，以固定开发集 24 条件 strict typed assertion F1 的算术平均选择；并列取较早步，无效/缺失保留固定分母，不读 test/BC8。当前没有启用 B，也不会运行这四次评估。

## 冻结日程与优化目标

`formal_preparation.verify_schedule` 直接读取已有 stratified_once 顺序和实测 token manifest，核对原始 18,725 个唯一候选、18,736 次呈现、尾部 11 次显式重复、1,171 组各 16 个样本、79,528,435 input tokens、529,136 target tokens、80,057,571 总处理 tokens。逐项核对 request/item 身份、顺序、前驱步骤、条件、token scope 和内容哈希。已有曝光分析只引用原文件及 SHA；不调用 `training_schedules` 或 `exposure_report` 重建它们。

| 设置 | 基线真实实现 | 正式准备建议 |
|---|---|---|
| optimiser | `torch.optim.AdamW`；直接传 learning rate，其余由冻结库默认补足 | 显式冻结 beta=(0.9,0.999)、eps=1e-8、weight_decay=0.01；不调参 |
| learning rate | 1e-4，117 步线性 warmup，之后按全局 1,171 步线性衰减 | 保留原公式；segment 不重启 warmup |
| 最后一步 | index 1170 的 LR=0 | 明确记录：1,171 次 `optimizer.step()` 不等于 1,171 次非零 LR 参数更新；不暗改已定日程 |
| decay / clipping | 全部可训练 LoRA 参数进入同组；global norm clip 1.0 | 保持；未对不同模块新增分组/权重 |
| accumulation | 每 microbatch 的 nonignored target CE 求 mean，除以 accumulation，再 backward | 固定 microbatch=1、accumulation=16、effective batch=16 |
| objective | microbatch=1 时，16 个样本的各自 target-token mean 等权平均 | 保留 equal-example objective，不改为全组 token-weighted CE |
| selected logits | `assistant_position_loss` 只为监督目标的前一位置生成 logits，CE 转 FP32 | 完整 transformer 输入不变；验证与 dense FP32 reference 的 loss 和 logits 梯度一致 |
| supervision | prompt/padding 为 -100；assistant JSON、EOS 与已有结束 suffix 均监督 | 不截断目标，不重复 shift；不将 padding token ID 本身当 mask |
| precision | base BF16、无量化；PEFT 的 adapter casting 依赖真实版本/模块 | 显式推荐并要求运行时核实 adapter FP32，保存实际 precision state；不凭配置名推断 |
| adapter | r16、alpha32、dropout0.05；七组 q/k/v/o/gate/up/down 投影；仅 `lora_` 可训练 | 保持原结构，拒绝额外可训练基座参数 |
| memory path | gradient checkpointing，use_cache=False，显式 SDPA | 保持；实际 CUDA kernel 与峰值由 4S/4P 测量 |

`formal_training.OPTIMIZATION` 是显式配置建议，正式配置仍须与执行批准一起确认。JSON roundtrip 不因 tuple/list 表示差异改变配置身份。不同 microbatch 大小时“各 microbatch token mean 的平均”一般不是同一目标；目前不批准训练 batch-size 优化。若 4P 以后建议变更，必须证明仍精确实现相同 equal-example loss，而非只比较吞吐。

`production_lora.fit` 新增可选 checkpoint sink、step interval 和显式 optimiser kwargs；默认仍可走历史保存函数。政策 A 的 `checkpoint_selection_policy="final"` 禁止 `score_fn`，最终状态不再等待不存在的 development selection。控制流 synthetic fixture 直接运行该函数 AST，验证两个 segment 的全局游标、LR 与 equal-example accumulation；没有 Torch/NN 构造或训练。

## 固定开发集诊断

从 BioRED dev 单独选择 50 positive + 50 negative，先覆盖该 stratum 内实际存在的原生 predicate、native type 与 native pair，再用 seed 13 的稳定散列顺序补足。100 个不同候选在全部 24 条件共用，共 2,400 请求。缺少的类别如实报告，不能把 principal population 没有的 Organism/CellLine 编造成覆盖。

算法只看 dev 标签；test/BC8 不能影响抽样。平衡且覆盖优先的样本不是自然 prevalence 抽样，诊断 F1 不应当作完整开发集无偏估计。政策 A 仅计划一次最终 adapter 的诊断；任何额外 zero-shot baseline 或中途诊断都另列成本和许可。

实际 request/reference/token 子清单、每条件精确 input token 和 output 上限、源文件 SHA 都只保存在 BP1。复用已有实测 token 和 prompt，不改写提示词、不重新 tokenize 全体、不执行开发集推理。generated tokens 仍是计划期望/上限，不称实测输出。

## Checkpoint 生命周期与恢复

`formal_checkpoint` 使用 immutable `step-NNNNNN` 目录。完整 state 写入 `.pending-*`，fsync 文件、manifest 和目录后一次 rename，再 fsync 父目录。`COMPLETE` 绑定 manifest digest，manifest 保存 artifact 大小和 SHA256。只接受连续先前已验收进度；重复步、回退、错误游标、身份不符、缺失 RNG/optimizer、破损文件或 incomplete receipt 都拒绝。中断的 pending 目录保留用于人工检查，不视为可恢复 checkpoint；不自动删除或覆盖已接受目录。这是 checkpoint 发布协议，**不是第二本资源账本**，锁复用项目已有 POSIX utility。

完整 state 使用现有 `_package`，包含 adapter、optimizer moments/groups、LR scheduler 全局状态、step、microbatch cursor、Python/NumPy/Torch/CUDA RNG、完整 config、fingerprints，以及新增的显式 precision state。checkpoint identity 另绑定 base revision/文件 SHA、tokenizer/environment、dataset/schema/prompt、训练及 token manifest、顺序 hash、config、代码 commit 和政策 A。正式生产 callback 必须验证实际 adapter tensor dtype 后才能写精度记录。

恢复只在完整 optimiser-step 边界：microbatch=1 时 `presentation_cursor = microbatch_cursor = step ×16`。`fit(steps=end_step,total_steps=1171)` 的 `steps` 是**全局结束步**，不是本次新增步数。传入完整原始 microbatch 序列，由 `BatchCursor.skip` 跳过已接受部分；不能先截取剩余数据又重复 skip。不得重新洗牌、重建采样或重启 warmup；初始 seed 13 与 resume 时恢复 RNG 是不同操作，resume 后不能重新 seed。

规划 segment 为 0–250、250–500、500–750、750–1000、1000–1171；真实 walltime 不支持时，只能在原日程的已有 step 边界进一步切分。训练循环还保留约 20 分钟的时间触发，分配终止前提前量必须根据实测 checkpoint/reload 开销确定，不能机械采用 250 步或 60 秒。没有进展的中断不得覆盖先前 accepted checkpoint。

实际 neural fresh-process resume **尚未证明**：4S 必须在获批 GPU 上验证重新加载 base+adapter+optimizer+RNG、下一批、LR、精度及进度一致性，才可批准跨 allocation 正式训练。基线 integrated smoke loader 会预先 attach LoRA，而 `fit` 新运行也 attach；正式 dispatcher 必须与 4S 核实“一次 attach”边界，不能直接把 smoke 循环当正式训练入口。当前 `formal_training.fit_arguments` 只是 opt-in 接口，没有启用正式 GPU dispatcher。

## 推理 work units 与输出验收

正式 population 不变：每个 learning setting 的 BioRED test 150,600 请求、BC8 638,160 请求，合计 788,760；两种 setting 合计 1,577,520。每个 dataset/condition/setting 按原 request 顺序切分，初始每 unit ≤128 请求且 input tokens≤1,000,000。单条超限仍保留为明确 oversized singleton；等待更合适的已批准 allocation，不能删除、截断或擅自重试。

每 unit 固定 request IDs、源行范围、dataset/split/E/P、原 task/tokens SHA、token sequence identity、精确 token workload、模型/prompt/decoding 来源身份，以及稳定 output suffix。最终路径还必须置于确切 execution identity 的外部目录下。执行 commit、实际 adapter 与资源批准绑定完成前，所有 unit 都是 `executable=false`。零样本的 adapter 为明确 `none`；SFT 的实际 adapter 暂缺，不能把历史 `UNTRAINED_SHARED_ADAPTER` 变成可执行模型身份。

`bound_resource_workload` 将已绑定 unit 转回 Stage 4D 的 `resource-workload-v1`；科学输入/token/condition/order 完全一致。唯一 `ResourceLedger` 继续负责 reserve、claim、提交不确定性恢复和 sacct 结算，本阶段不创建预算或 reservation。

`formal_acceptance.ledger_record` 复用 `joint_contract.prediction_record/parse_output`。保留 raw output、实际 finish reason、runtime status、tokens、执行/资源身份以及 valid_positive、valid_negative、invalid_label_or_shape、parse_failure、incomplete_output、runtime_failure。缺失为 `missing_prediction`，没有伪造预测行。只有实际 EOS 被标为完成；length/其他未知结束不能自动视为成功。

`completeness` 验证每条参考身份、实际执行身份，重新严格解析 raw 输出；不能以伪造 status 把失败改成 negative。固定分母保留全部请求。execution completeness 与 correctness 分开：已完整记录的无效或运行失败也属于终态，不自动重试；尚有 missing 的 unit 不给完整 reuse receipt。receipt 必须绑定真正经过校验的整份 ledger 内容及顺序，文件变更或任何 execution identity 变化都不能复用。

中断后的 complete unit 原样复用；partial unit 的已知输出保留，未确认请求显式列出。任何继续生成需新批准和 reservation；本接口不自动重跑整个 unit，也不重复生成已经接受的请求。

## 真实 adapter 的未来验收

`formal-adapter-v1` 必须是 accepted、non-synthetic、role=formal_final、1171 steps/18736 presentations、政策 A 的 step1171；完整身份匹配正式 checkpoint，SHA inventory 必须覆盖实际 PEFT 目录所有文件（manifest 本身除外），至少含 `adapter_model.safetensors` 和 `adapter_config.json`。必须能核验真实 final checkpoint receipt 和 training acceptance receipt；仅填写哈希字符串或 step 数不够。

拒绝 smoke adapter、占位符、半程 checkpoint、base/schedule/config/schema/prompt/environment/code 不符、缺文件或 checksum 错误。`load_accepted_adapter` 是未来在现有 integrated gates 已通过后调用的 PEFT unmerged 单 GPU 接口；不 merge 权重，不切换 backend，不创建新预算。实际模型尚不存在，该接口未执行，仍须 4S 的加载/行为验收和独立授权。

## 常规评价

`evaluate_condition` 复用 `joint_evaluation.evaluate/common_space` 和 `integrated_acceptance.typing_breakdown`：argument typing、document-entity modal aggregation/abstention、pair typing、within-entity consistency、relation existence、predicate micro/macro、strict typed assertions、合法共同粗空间、gold residual/non-residual 与 native-type 分解均从 accepted ledgers 重建。E0 typing 不报告有意义的准确率，失败保持固定分母。共同空间只能沿已冻结父映射下投，不从粗类别猜细类。

先做 manifest/ledger completeness，再做确定性常规报告。没有生成科学测量占位值；没有实现 Stage 7 的统计推断。政策 A 的 dev diagnostics 不能改变 final adapter 接受规则。

## 资源规划、波次与必须补齐的测量

训练、zero-shot、开发集诊断、adapter load/SFT evaluation、checkpoint/recovery 分开估算。已有 Stage 4R measured token counts 不等于 measured throughput。`formal_planning.estimate_unit` 复用 Stage 4D estimator，要求明确 setting 和 condition scope，实测报告须绑定精确执行身份及最大长度覆盖；不能把 zero-shot 吞吐套给 adapter。

初始 proposed wave 是单 GPU、并发 1、最多 1 小时的界限，非批准；从精确请求/step 单位计算预留上限。输入很长或成本超界的 unit 保留为 `requires_smaller_execution_unit`，缺实测的保留为 `awaiting_profile`。训练的 250-step 组只是规划组，测得无法在时限内完成时必须细分，不能超时后自动重启。全部条件即使超过项目可用资源仍完整列示。

BP1 保存单独的 hypothetical sensitivity 情景，token/s、加载和 checkpoint 秒数均明确是假设。请求时长随该条件的实际 token workload 改变，不假设各 E 的请求吞吐相同；不假设 prefix cache 收益或多 GPU 线性加速。measured 情景目前留空，等待 4S/4P。

必须补齐：真实 GPU/显存与分区可用性；每 setting 和长度范围的 prefill/decode、batch/padding、cold model/adapter load；训练完整 processed tokens/s、step 时长、显存；checkpoint write/hash/export 和 fresh-process reload 开销；实际 allocation GPU TRES/秒数与 billing 分开。若引入 cache，由 4P 另外证明 exact token prefix、mask、position、adapter 和输出行为等价。本阶段不实现缓存。

## 保存方案

BP1 外部工作目录保留正式 accepted checkpoint、至少当前和上一 accepted resume state、最终 adapter、所有 prediction ledgers、常规评价、实验/执行/资源清单、实际 accounting 和 source/environment/model provenance。默认保留全部已接受进度；不能为了空间自动删除历史 checkpoint。明确批准并完成 checksum 归档后，才另行讨论中间 optimizer state 的保留窗口。

BP1 是计算工作存储，不能当作灾难备份；[ACRC 系统政策](https://www.bristol.ac.uk/acrc/high-performance-computing/hpc-systems-policy/)明确不保证备份。[RDSF](https://www.bristol.ac.uk/acrc/research-data-storage-facility/)提供长期研究保存。研究者已确认沿用现有 RDSF 项目区域，准确路径只记在 BP1；具体正式结果归档子目录待确认，当前确认不授权传输。本阶段不发起大传输、不写 RDSF、不重复归档 base weights，也不自动创建长期目录。

## 验证和交接

回归包括冻结训练顺序/尾重复、deterministic shards/oversized retention、同一 dev 样本、缺失/失败输出、receipt reuse、真实 adapter gate、完整 checkpoint、损坏/中断写入、重复步骤、身份、scheduler/cursor continuation，以及 unequal target lengths 下 selected/dense loss 与梯度。tensor tests 只做 synthetic 数组算术，控制流测试只用 Python scalar stubs；两者都不证明神经模型恢复或 GPU 容量。

私有交付以 BP1 `REPORT.zh.txt` 和 completion/delivery receipt 为准。Git 只保存通用实现、协议、合成 fixture；不保存真实文本、ID、映射、账户/路径或新产生的私有研究汇总。剩余决定为正式完整配置/预算/分配审批、实测驱动的 wave 边界、真实 fresh-process resume 与 adapter 验收、长期归档子目录。政策 A 已确认，无需再问。
