# Stage 5I：生产接口集成与实测准备

本页保留首轮交付记录。后续账本实现、Stage 4S 修正合并和六步合并 profiling 提案，以[续接说明](resource_phase_continuity.zh.md)为准。

当前为 PARTIAL INTEGRATION READY — AWAITING FINAL STAGE 4S。本阶段不运行神经模型、不提交 GPU、不创建资源预留。正式推理、训练及优化模式仍需独立授权。

完整合并共同基线 `9628b3ebfd02000ca0fa5a542fb9a0f39caa29bc` 上的 Stage 4P `809f4851bbe172a8415cd143e6eb90b967c7acc5` 和 Stage 5A `84d481fbb94a7b84e1a7a356381d39fc68f2d81b` 历史。两次合并无冲突。原分支不改动。Stage 4S 已知 `b6b1908c5c19b595abc51b46c0aafeeca6ed3318` 只作差异审阅，不作为最终修正或实测结果合并。

## 重叠修改与待合并约定

| 文件 | 本分支保留/新增 | Stage 4S 最终合并要求 |
|---|---|---|
| production_lora.py | Stage 5A 的显式 AdamW、正式 checkpoint sink、全局步数/恢复边界 | 保留最终单次 attach 和逐 batch/update 观察；不得丢失正式 checkpoint/optimizer 参数 |
| assistant_loss.py | 原 selected-position logits 与 microbatch=1 的逐样本均值 | 合并 observer 参数，保持因果位移和损失不变 |
| production_inference.py | Stage 4P 预 token batch/cache；参考后端补实际 generated_ids，缓存复制计时 | 保留参考与优化输出的一一对应；不能只保存解码文本 |
| stage4_integrated_execution.py | production_wave 分支、已验收 formal adapter 的 unmerged PEFT 入口 | 保留权限检查、load/transfer 观察与最终唯一训练 attach 责任方 |
| prepared_qwen.py | 继承冻结 offline BF16/SDPA 加载，不改模型配置 | 合并 verification/load 计时，不取消 hash 校验 |
| bp1_runtime.py | 同一 allocation claim 内分派生产入口，使用 Slurm 剩余时间 | 保留 Stage 4S 观测/异常输出；生产分派不得覆盖 smoke 路径 |
| README/docs | 原 Stage 4P、5A 文档均保留 | 追加最终修正及实测证据链接，不能将旧失败包写成通过 |

本分支没有另写 LoRA 双重注入修正。训练正式执行仍被最终 Stage 4S 单次 attach 合同挡住。该项只有合并最终修正后才能进行对应运行时合同测试。

## 唯一生产推理路径

`bp1_runtime → IntegratedBinding → production_execution.execute_wave`。仍由原 ResourceLedger reserve/claim、审批、文件 SHA、环境、实际 Slurm allocation 和冻结 token 检查控制执行。配置以 integrated task 的 `production_wave` SHA 引用绑定；不能靠直接调用后端绕过生产入口。

production-wave-v1 包含 purpose、完整 execution_identity、cache_identity/model_epoch、ordered units、resource_item_ids、request_ids、mode、可选 prefix 与单独 prefix-build item，以及经批准的 batch 时间预留/停止余量。formal 默认 uncached_b1；uncached_b2 和 prefix_b1 必须提供 SHA 绑定的真实 paired acceptance，且模式、实际 adapter、环境及 immutable model epoch 相同。efficiency_profile 例外只允许已明确审批的固定 dev 对照，不产生正式模式验收。

参考模式仍从冻结 rendered prompt 经原 Transformers 路径执行；预 token 输入在 prepare_wave 时与同一 tokenizer 的完整渲染逐 token 核对。输出统一经 joint_contract 严格 parser、formal_acceptance ledger/receipt，保存 generated_ids、EOS token IDs、raw、finish、解析和 execution status。EOS 不完整、错误 JSON 等仍保留其真实状态，不当作正确负例。

每个 unit 按顺序立即发布 immutable row、最终 JSONL 和正式 unit receipt。失败/停止保留已完成 unit 和部分 row，progress 记录精确 unfinished resource IDs；没有自动 retry。强制终止可用 `recover_partial` 只读重建已发布/未发布身份，不能推断未发布的计算从未发生。实际 GPU 用量必须按完整 allocation 的 sacct 结算。Python 的提前停止是软边界；Slurm 信号和硬时限提供总时限约束，不截断输入来适配预算。

## 工作单元与分配

13,906 个 frozen units 是恢复/科学验收边界，不是 13,906 个作业。`production_waves.pack_waves` 可按相同执行身份顺序打包多个 units，每 wave 一次 load，同一 exact prefix 一次 build，逐 unit 独立发布。测量必须绑定 unit token identity 与完整执行 identity；load、generation、publication、prefix build、cache copy 都计入。保守 margin 和 stop allowance 显式列出，按 Slurm 分钟取整；超过时限或缺测的 unit 原样保留为待处理，绝不丢弃或截断。没有实测时 allocation 数量、最佳时长及 GPU 预算均为 null；不假定一小时。

缓存身份由完整 checkpoint/实际 adapter/tokenizer/BF16/SDPA/绝对位置/RoPE/environment/model mutation epoch，加 exact prefix token 序列共同绑定。PrefixSnapshot 限于该 model instance，工作副本独立 deep copy，不能混用 base/adapter。prefix_build 和 cache_copy 分别同步计时；共享副本的首次保存包含在 build 时间中。理论避免的 5,904,214,784 次前缀 token 出现次数不是实测加速。

## 精确配对验收

`production_acceptance.compare_pairs` 要求相同顺序和完整科学输入/执行身份，逐项对比 generated token IDs、raw、EOS/finish、完整标志、解析 assertion/status 和 input token 数。runtime、显存、build/copy 成本单列，数值差异但 token 不变单列。缺真实运行/显存观测、缺项、合成材料或任一输出不同都不能启用优化。F1 相同不足以证明等价。实际审核方须将原始 paired ledgers、receipt 与观测 SHA 一同绑定到审批，不能把布尔 accepted 字段当作独立科学证据。基础模型验收不适用于未来 adapter。

## 冻结训练与恢复提案

科学配置不变：Qwen3-8B revision b968826d9c46dd6066d109eabc6255188de91218；E0–E5/P0–P3；joint-inferable/2.0.0；seed 13；BF16 base、无量化、stratified_once 18,736 presentations / 80,057,571 tokens / 1,171 steps。policy A 取完成第 1,171 步，dev 只诊断。

microbatch 1 / accumulation 16，目标是 16 个样本各自 assistant-token CE 均值的等权平均，不是全 batch 按 token 加权。AdamW lr 1e-4、betas .9/.999、eps 1e-8、wd .01、global clip 1；warmup 117，保留全程 linear decay 和最终步 LR=0。LoRA r16/alpha32/dropout.05、q/k/v/o/gate/up/down 七组，gradient checkpointing、SDPA、selected-position logits。FP32 adapter 仅为推荐，须 Stage 4S 实际 dtype 和最终配置批准；本阶段不 cast。

fresh-resume 提案使用原序首三步：reference 0→3、独立 interrupted 0→1、fresh process 1→3。共三个 allocation、六次 optimizer updates、96 presentations、911,248 tokens；相对一次三步运行新增两次 allocation、48 presentations、455,624 tokens。全程 horizon=1171，不重排、不改变 step 组成。budget 待实测。

恢复前要求 adapter/optimizer、step/cursor/LR、Python/NumPy/Torch/CUDA RNG、dtype 和 next IDs 的序列化精确复原。独立 trajectory 的容差提案：loss rtol1e-4/atol1e-5，adapter/update rtol1e-4/atol1e-6，moments rtol1e-4/atol1e-7，元素级，非有限值拒绝；必须执行前批准，不能事后放宽。不同 process ID、唯一 attachment 和 scheduler horizon 均检查。不同 CUDA trajectory 不要求未经支持的 bitwise 一致。

## 禁用工作负载

- 推理效率：固定 48 dev requests，E2/P3、E4/P3、E5/P3 各 16；三个 modes 共 144 generations、3 prefix builds；ResourceLedger 共计 147 items、1,019,497 logical input tokens、55,296 maximum output tokens。
- 训练吞吐：原三完整 steps，48 presentations、455,624 tokens；与恢复重复工作分别列账。
- fresh resume：上述独立三 allocation、96 presentations、911,248 tokens。
- 未来实际 adapter：formal-adapter-v1 验收后，固定每个代表条件前两条，共 6 requests / 18 generations / 3 builds / 6,912 maximum output tokens。精确 input token 总量在 BP1 选择绑定，adapter identity 现为 null。此小检查不能替代更大覆盖范围的正式优化验收。

正式 adapter 仍须 step1171、policy A、完整 SHA inventory、准确 base/config 和 checkpoint/training receipts；smoke/profile adapter 拒绝。PEFT 不 merge，不能发明 adapter identity。

## 账本连续性与测量缺口

ResourceLedger v2 将整个文件绑定单一 approval SHA 和 matrix；直接换授权会被拒绝。本阶段不重置账本、不扩充既有 3,900 GPU-second smoke allowance、不创建预留。建议最小 v2.1 phase 扩展：同一 canonical path、同一 POSIX lock，每个 entry 固定其原 approval/workload/scheduler；原 entries/receipts/events/blocked flags 完整保留，所有 phase 共用单并发和 outstanding reservation 检查。按 phase 限额、跨 phase 累计实际支出和占用，过期历史仍按其原规则结算。迁移及新增 phase 必须另行实现审阅/审批，当前 v2 继续 fail closed。

已查到的旧 Stage 4S 包不含实际 verification/load、generated lengths/request timing、step/microbatch、GPU memory、checkpoint/restore 数据。所有新实际 GPU budgets 保持未定；不采用 Stage 4P 的 5,400 秒假设上限。待最终 4S 包接受后分别校准 inference、training、resume 和未来正式执行，再进行授权及账本扩展，不反复等待正在运行的独立会话。

## 验证

新增合成测试覆盖 exact outputs、identity rejection、disabled gates、multiple units/one load planning、partial persistence/hard-kill inventory、resource continuity、full-horizon resume 和容差规则；复用原 cache/position、batch correspondence、checkpoint、loss objective 与 resource accounting 测试。CPU tensor 检查只构造张量/标量 stub，不加载神经模型。最终 BP1 测试数量和私有绑定 SHA 以交付报告为准。
