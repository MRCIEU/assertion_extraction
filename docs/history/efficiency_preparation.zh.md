# Stage 4P：效率 profiling 准备

本阶段扩展现有 `production_inference`，没有新增常驻推理 backend，没有修改 `bp1_smoke`、`stage4_integrated_execution` 或其他会话的执行入口。研究用 manifests、精确输入、资源提案及任何性能估算只保留在 BP1。接口准备和 CPU 合成验证不代表实际 Qwen 输出等价、加速或 GPU 可行性。

## 已有路径审阅

| 代码位置 | 实现中可确认的行为 | 尚待测量 |
|---|---|---|
| `IntegratedBinding.load_assets` | `self.loaded` 阻止同一 binding 再次加载；每个 allocation 新进程仍需冷加载 | 各 GPU 的冷加载和搬运时间 |
| `validate_assets` → `load_verified_model` | 两个入口分别做完整文件校验，随后才加载同一 checkpoint | 两轮 hash 与磁盘 cache 的成本；本阶段保留完整性 gate |
| `prepare_task`、`bp1_smoke`、`transformers_generate` | 先重新渲染核验，再 encode 长度，生成函数又 tokenizer 编码 | 重复 CPU 工作占比 |
| `transformers_generate` | 支持左 padding、多 prompt、按 padded width 提取结果；普通 `generate` 内逐 token 循环 | batch 2 的吞吐/显存与输出差异 |
| `bp1_smoke` | 每批 generation 独立，逐行写并 flush；没有跨请求 prefix cache | 重复 prefill、写入和 Python loop 的时间 |
| `production_lora.fit` | micro-batch 传设备、逐 micro-batch loss→float 同步；首步保存并读回 checkpoint，后续有周期和末尾保存 | optimiser step、同步及 checkpoint 的成本 |
| `assistant_position_loss` | 全上下文 transformer，仅对监督目标前一位置计算词表 logits；mean reduction 不变 | 长序列 forward/backward 与实际 kernel |
| smoke training 配置 | BF16、SDPA、gradient checkpointing、`use_cache=False` | kernel、显存、设备容量 |

另有已存在的训练接入风险：`IntegratedBinding.load_assets(training=True)` 和 fresh `fit(resume=None)` 都会进入 `attach_lora`。这是静态调用链发现，不能据此宣称实际重复 adapter 已发生；交由 Stage 4S 核验，不在本分支改其执行流程。现有 `fit` 的 step observer 在同步后计时，但不包含该步之后的 checkpoint 写入；不能把这些 step 时间直接称为 allocation 总耗时。

## 有界 batching 扩展

`production_inference.transformers_generate_tokens` 接受已经核验的 token IDs，复用现有 Transformers `generate`，不重新编码 prompt。调用方先经过既有资源、资产和 allocation gates，并保持已加载模型。

- `efficiency_preparation.token_batch` 只接受 batch 1/2，核对 request ID、token SHA、长度、每请求输出上限和上下文上限。无截断、无 schema/文本删减。
- 左 padding 和 attention mask 显式构造；有效位置从零开始，pad position 为 1，与固定 `GenerationMixin` 一致。生成时让 Transformers 从 mask 推导并逐步更新位置，不传入不会增长的固定 position IDs。
- 同批必须有相同 `max_new_tokens`，否则拒绝；不会为方便 batching 改写某条请求的上限。保持 greedy、一个返回序列及模型现有生成配置。
- `extract_outputs` 核对整个输出批次与 padded input 前缀，再恢复 request ID、token 数、EOS 和完成状态。缺失、额外、重排或越界结果导致整批失败。
- tokenizer 的 pad/EOS 处理保持旧接口语义；未遇有效 EOS 的长度截止或提前 pad 不能当作完整 JSON。解析继续使用既有 `parse_output` / binding 分类接口。
- `publish_profile_batch` 原子写入一个完整批次 artifact，不覆盖已有结果。未完成批次不发布成功记录，先前批次保持不变；失败停止，资源结算仍由 Stage 4D 管理，没有自动重试或第二套 ledger。

未声称 batch 1/2 bitwise 相等。未来成对比较需要同时检查 generated token IDs、raw text、完成状态和解析结果；不同输出不得自动覆盖基准。

## 精确 prefix cache 原型

依据固定版本 [Qwen3](https://github.com/huggingface/transformers/blob/v4.56.1/src/transformers/models/qwen3/modeling_qwen3.py)、[DynamicCache](https://github.com/huggingface/transformers/blob/v4.56.1/src/transformers/cache_utils.py) 和 [GenerationMixin](https://github.com/huggingface/transformers/blob/v4.56.1/src/transformers/generation/utils.py) 源码：Qwen3 支持传入 cache，RoPE 后的 key 写入可变 cache；`DynamicLayer.update` 会拼接 key/value。不能把同一个可变 cache 顺序传给不同请求。

`prepare_prefix_snapshot` 是未来获批比较才能调用的最小 prefill 函数；仅固定 Transformers 4.56.1、Qwen3、BF16、eval、full attention、默认 RoPE。它只 forward 精确 prefix，显式设置从零开始的 cache/position IDs，保留 last-position logits，之后保存独立 snapshot。Stage 4P 不调用该函数。

`PrefixSnapshot.fork` 要求完整输入以同一 token 序列开头且仍有 suffix，核对 checkpoint、adapter、tokenizer、精度、attention、RoPE、环境、immutable model epoch 和同一模型对象，每个请求 deep-copy cache。后续 generation 收到完整 input IDs 和完整 mask；固定版本的准备方法去掉缓存 prefix，并把 suffix 的 cache/position IDs 从 prefix 长度开始。任何训练、adapter 切换或权重更改都要求丢弃 snapshot 并更新 model epoch；调用方不能沿用旧 identity。

缓存路径先限制 batch 1。真实 `DynamicCache` 的 CPU tensor 合成测试检查 clone 后互不污染、repeat-interleave 后两行独立以及 suffix 切片/位置/mask；这些测试没有神经网络，不证明 Qwen 数值或生成等价。实际采用必须通过同输入、同 checkpoint/adapter/精度/解码的 cached/uncached 成对测试。

BF16 full-attention KV 理论大小为 `2 × layers × kv_heads × head_dim × 2 bytes × tokens × batch`。原型同时保留 canonical 和 working cache，至少需要两个 prefix 副本；concat、临时 clone、suffix、解码增长、模型权重、activations 和 allocator 会增加实际峰值。逐条件数值保留 BP1。不能把少算的 prefix token 百分比换成速度提升百分比，suffix attention 仍访问 prefix KV。

## Profiling 与测量边界

初始 inference 只比较固定 development 请求在 reference uncached batch 1、pre-tokenised batch 2 和 prefix-cache batch 1 下的表现。每个代表条件约 16 条，同一模式内不改变原始请求次序。cached path 建 prefix 的 forward 是额外工作，必须计入 Stage 4D workload；参考模式中的完整 prompt 计数不能从资源上限中扣掉理论节省。实际 adapter 尚未冻结时先做 base/none；shared-adapter 等价验证另行绑定并计预算，不能共享 base cache。

训练使用 frozen `stratified_once` 最前方覆盖 short/medium/long 的完整 optimiser-step 前缀，不挑散乱 micro-batch，不按长度排序。保持 batch 1、accumulation 16、原始完整训练 horizon、seed、学习率 schedule、loss reduction、checkpoint 行为。未来调用现有 `fit` 时，`steps` 是该前缀终点，`total_steps` 必须是冻结全程 horizon，不能把短 profiling 步数作为新学习率 horizon。length bucketing、packing、改变 micro-batch 或梯度归约均不属于此次实现。

`ProfileTimings` 为 verification、load、token checks、cache copy/build、generation、output write 和 checkpoint 阶段提供同步计时边界。未来设备调用必须传入该 allocation 的 `torch.cuda.synchronize`。`ForwardTimings` 是可移除的 forward hooks，仅观察实际模型调用；第一调用记录 cold/suffix prefill+logits，后续记录 decode forward。它不能分离 prefill 与 logits，也不能把 first forward 时间冒充 TTFT；TTFT 在没有 emitted-token callback 时为 null。同步 hook 会引入测量开销，必须报告。

`memory_observation` 区分 allocated/reserved 峰值、cache tensor bytes 与带 PID/UUID/时间的外部进程显存样本。设备利用率不能自动归属某进程，没有可靠采样时 null。吞吐分别使用实际完成请求数、生成 token 数和对应计时区间；失败不得当作完成请求。完整 allocation 消耗使用唯一 Stage 4D ledger 的 terminal sacct TRES，不能从模型运行时间推算。

BP1 禁用提案记录具体输入、重复模式、额外 prefix build、训练 step 和 token 上限。Stage 4S 测量未取得时，实际预算保持未确定；假设 walltime ceiling 不是运行许可、时长预测或 GPU 容量承诺。Stage 4S 需提供版本及输入身份绑定的 verification/load/生成/step/checkpoint 时间、输出 token 数、峰值显存、设备/driver、失败或 OOM、以及 terminal allocation accounting。该阶段拥有 GPU 提交；本分支没有 scheduler controller。

## 备用 backend

[vLLM 模型表](https://docs.vllm.ai/en/stable/models/supported_models/)列出 Qwen3 和 LoRA 支持；[LoRA 接口](https://docs.vllm.ai/en/stable/features/lora/)及[自动前缀缓存](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/)可作为备用方向。现有 BP1 Torch/Transformers 环境不能据此视为兼容：vLLM 的 [GPU 安装说明](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/)要求匹配其二进制 PyTorch/CUDA，并推荐隔离环境。没有安装或下载框架。

目前不建议切换：现有 Transformers 已有可做受限配对验证的 cache 机制，尚无测量证明预算无法满足。若该路径验证失败或实际预算不能满足，再固定一个具体 vLLM 版本，验证 GPU compute capability/driver、BF16、长上下文、adapter 权重与 prefix 隔离、greedy/EOS/max tokens、raw output/parser 对应；明确关闭非协议 decoding 默认值。RTX 3090/A100 名称本身不能证明部署和显存可行，不能直接复用历史 vLLM wrapper 作为本任务已验收 backend。

## 验证

通用 tests 使用合成 Python 数据；`test_efficiency_transformers.py` 在固定现有 CPU 环境使用真实 cache/generation 输入准备类及 tensor，生成结果由普通 Python stub 返回，不构造或运行神经模型。新接口没有自动接入 Stage 4S，执行仍需其明确的资源绑定和受限配对验收。
