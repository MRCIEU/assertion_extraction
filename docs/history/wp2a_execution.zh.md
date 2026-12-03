# WP2A 推理效率测量接口

`wp2a-profile-wave-v1` 经现有 `production_execution`、`bp1_runtime` 和 ResourceLedger v2.1 执行。它只覆盖已固定的 48 个 BioRED development 请求（E2、E4、E5 × P3），不是新的推理后端。完整研究者规范、科学输入、审批、派生 attempt 和输出均保存在 BP1。

A allocation：EX1 batch 1、EX2A batch 2、按条件有界选择的 batch 4/8。B allocation：三个精确 prefix build 和 EX3 batch 1，然后释放参考模型，进行一次完整校验后的直接 GPU 加载及 EX4 六请求验证。可选批次要求较小批次完整、输出严格相同、具有吞吐收益和预测内存余量。OOM 后必须完成清理与同步、核验常驻内存，才能继续独立条件。无递归提交或自动重试。

每个操作及 warm-up 都是资源 workload 的独立 unit。计划上限为 A 235 次 generation（其中 43 次 warm-up）、B 54 次 generation 加三次前缀构建。未执行可选操作仍记录为 skipped，账务按整个 allocation 的实际 GPU-seconds 结算。配对验收不以 Slurm COMPLETED 或 runtime complete 代替。

Transformers 4.56.2 的兼容性保留完整 prompt 和 mask，由 GenerationMixin 按既有 cache 长度生成绝对 cache/position 索引；每个请求深拷贝前缀状态。真实 DynamicCache 的 CPU tensor 测试检查隔离、增长、suffix、padding 和位置；实际神经输出仍须在本次固定 48 请求上严格配对。EX3 内存不足可以按条件跳过。

EX4 保留第二次完整 checkpoint hash 校验，不声称文件系统不可变，也不复用未经证明的 hash。直接 GPU 放置不使用 offload 或量化。构造和放置交错的时间记为合计，分项不可观测时用 null 及原因。

输出目录含 `reference_load.PRIVATE.json`、可用时的 `alternative_load.PRIVATE.json`、按操作的 `operation-NNN/operation.PRIVATE.json`、`batch-NNN.PRIVATE.json`、`status.PRIVATE.json`、`failure.PRIVATE.json`，以及 `timing.PRIVATE.json`、`progress.PRIVATE.json` 和 `completion.PRIVATE.json`。batch 记录原始响应、生成 token IDs、输入 SHA、EOS、解析状态、正向计时和显存点采样；批内无法独立测量的请求耗时不能伪装为逐请求时延。报告需注明 hooks/CUDA 同步测量开销。

`wp2a-delegated-authority-v1` 绑定研究者规范、既有 resource envelope、精确科学身份和全部 operation units。在 canonical ledger 的 POSIX lockf 临界区内核验工作包累计实际消费加未结算最大预留不超过 14,400 秒；项目仍限 21,600 秒、并发二、原有效期。每个逻辑实验至多两次 allocation attempt，恢复必须有终态账务与具体修正证据。历史条目保持原样。

提交后只进行一次短期 scheduler/startup 核验，写 BP1 handoff 和 resume manifest，然后 detach。恢复时先读取完整规范，取得已有输出并结算，再配对验证 generated IDs、raw、EOS、输入身份和解析/类别状态；不重新运行已完成参考请求。正式成本估计使用既有全条件 token inventory，区分直接测量、插值、外推及尚无 adapter 的 SFT 预测。
