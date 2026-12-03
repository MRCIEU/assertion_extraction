# Stage 6B：语义评价器操作衔接

从 Stage 6A 的 `25a69b9777de200662ba3bdfd1cc9cdebed247f3` 继续，沿用同一隔离分支。研究协议、来源库存、句子身份、Qwen prompt、层级、训练日程均不改。获取、CPU sanity 与正式全量执行分别审批；NLI 和 certainty 各自保留状态。实际完成状态以 BP1 私有交付收据为准。

## 获取与环境

NLI 仅使用 Stage 6A 的 6 文件 allowlist，固定 `FacebookAI/roberta-large-mnli@2a8f12d27941090092df78e4ba6f0928eb5eac98`，1,428,409,833 bytes。固定版本[模型卡](https://huggingface.co/FacebookAI/roberta-large-mnli/blob/2a8f12d27941090092df78e4ba6f0928eb5eac98/README.md)声明 MIT。[ACRC 传输文档](https://www.acrc.bris.ac.uk/protected/hpc-docs/transferring_data/index.html)已通过认证浏览器阅读，提供本机 SCP 到 BP1 work 的方式；个人配额按[Storage](https://www.acrc.bris.ac.uk/protected/hpc-docs/storage/index.html)中的 `user-quota` 核验。研究者已单独批准本次 NLI 获取，公开文件经本机临时中转，BP1 CPU 作业内逐文件 SHA256 验收后清理本次临时副本。研究文本不进入中转。没有另取 PyTorch/TF/Flax 权重。

NLI 复用已有 Torch 2.5.1 / Transformers 4.56.1 / tokenizers 0.22.0 / NumPy 2.0.2 / safetensors 0.4.5，不新增包、不修改环境。只用 safetensors，离线、本地固定路径、CPU FP32、eval/no-grad、trust_remote_code=False。预检仅导入类、读取 tokenizer 和 safetensors header，不构造神经模型。

certainty 的固定 `.bin` 权重许可仍未解决。Stage 6A 已检查模型页面、metadata/discussions 和官方代码仓库；本轮复用该证据，不重复相同无结论搜索，也不把代码 MIT 当权重许可。作者联系草稿见 `certainty_permission_request.txt`；没有发送。该 checkpoint 不获取、不加载、不转换，不替换模型。

已有环境的只读 metadata 检查发现 Torch 2.14.1 / NumPy 2.5.4 / Python 3.13 候选，但缺少 Transformers/tokenizers，尚不能称为可运行 certainty 环境。推荐在与 Qwen 独立的位置创建继承该既有 Python 环境的私有 venv，只在其中补齐 pinned Transformers 4.56.1、tokenizers 0.22.0、safetensors 0.4.5 及解析出的必要依赖；不改共享环境，不新装 Torch/GPU runtime，不源码编译。**单独拟议 package 下载上限 100,000,000 bytes、展开后 500,000,000 bytes**，超界停止。实施前需形成全部 wheel 的精确版本/平台/SHA 清单、证明继承包身份、通过 import/`pip check`，并另获安装许可。当前未获取包、未建环境，不把此方案写成已验证兼容。

[Transformers 4.56.1 加载保护](https://github.com/huggingface/transformers/blob/v4.56.1/src/transformers/utils/import_utils.py)要求 `.bin` 的 Torch 至少 2.6。certainty 入口保留该保护并做 `get_unsafe_globals_in_checkpoint` 静态检查；有额外 globals 即停止，不加 allowlist、不用 unrestricted pickle。`weights_only=True` 仍由 Transformers 执行。通过版本门槛不等于已经验证未知 checkpoint 的安全或科学表现。

## 固定 CPU sanity 与运行前解释

NLI 仅固定 10 对 synthetic 输入，2 CPU、12 GiB、20 分钟、batch1，总输入最多 5,120 tokens；原生 pair encoding，完整计数后超过 512 标记 unassessable，不截断、无 GPU fallback、无重试。当前十例有 identity 与类别继承案例，**没有独立的词汇 paraphrase 对**；保留原十例，不夸大覆盖范围。

`semantic_readiness.NLI_INTERPRETATION` 在神经结果前固定：identity 和 fine→coarse 应为 E；negation 应为 C；hedging、association→causation、遗漏细节、coarse→fine、masked identity 和 conditional omission 不得判为 E。原手工预期 N 但实际 C 会单独记录分歧，不当作 false support。external named identity 只做 recoverability 诊断，不将名称知识记为显式文本信息。基础关系/限定语失败停止相应 support 与 completeness；类别/遮蔽失败停止类别支持和 masked completeness。所有三概率、argmax、长度、耗时、CPU/RSS 和缺失状态保留。不拟合阈值或选择另一 evaluator；十例通过也不证明一般生物医学有效性。

certainty 仍为 8 个固定 synthetic 句子、2 CPU、8 GiB、20 分钟、batch1、480 padded tokens。保留 60-token truncation、右 pad、原 predictor 不传 attention mask、raw 单一 scalar、1–6 人工量纲，不 clip/概率化、不造目标分数。只有精确权重许可、安全环境、获取和独立 CPU 执行审批齐全后才能执行。

CPU runner 的 exclusive attempt journal 防止同一输出被自动重跑，逐请求保留已完成结果。异常记录 runtime_failure/后续 missing，不把失败变 negative；加载失败不会伪造已执行请求。CPU 分配、失败分配及 sacct 记录均私存，和 GPU expenditure 分开。hard-kill 可能仅留下 journal，需按预声明输入显式补全 missing 收据，不能自动重新运行神经任务。

## 全量 certainty 提案

沿用 1,000 documents、11,103 occurrences、11,071 unique inputs、664,260 padded tokens，绑定 Stage 6A 现有请求及 occurrence 链接。尚无 accepted certainty sanity，因此实测 throughput、全量秒数和 wave 请求数保持 null。`certainty_inventory_proposal` 接受未来 accepted sanity：forward 秒数=N/r；每波上限 20 分钟，按加载开销和 25% 规划余量计算请求上限，2 CPU/8 GiB、并发1、无重试。极长原始句子的 tokenizer 开销及 truncation 比例须纳入验收，八句吞吐不是完整语料性能保证。

全量执行须独立批准，sanity 许可不能启用它。不跨 schema 重算相同文本，不提前把句子分数赋给文档关系；主 downstream 分析限 accepted single-sentence finding，multi-sentence/unavailable 单列。

## Qwen method binding

`SemanticBinding` 继承现有 `IntegratedBinding` 的资产、分配、模型加载、reservation claim 和 sacct reconciliation；`integrate` 按 `semantic-task-v1` 选择语义子类。继续使用 `bp1_runtime`、`bp1_smoke.execute_backend` 和 production generator；没有新 backend、scheduler 或资源账本。全部未来 allocation 仍由 Stage 4D 单一账本控制。CPU 准备不会调用 load_assets。

语义任务绑定原 Stage 6A requests/workload、具体 method protocol、来源文本哈希、精确 messages、Qwen tokenizer/chat template、token IDs、2048 输出上限、batch1、greedy/thinking=false、base adapter=none。`not_applicable_pair_semantics` 是独立合同标识，不是抽取类别。定位请求从原始 source/mentions 重构校验；分解保留一个固定 finding 的 offsets 和 occurrence 身份。未来需要该语义任务自己的 resource proposal/approval/有效期及 code identity；不能复用 extraction approval。

解析分别调用 `parse_pair_localisation` 和 `parse_atomic_recall`，原始 responses/finish reason 永久保留。located、not_found、ambiguous、unavailable、incomplete、parse/source failure、missing 可区分，未把 valid JSON 当语义正确。category validity 指标对语义任务不适用，不据此声称类别准确率。结果以 exclusive 收据和 SHA 封存，包含 partial ledger；`verify_results` 检测改动，`cache_results` 复用既有 MeasurementCache，不覆盖冲突。未来 Qwen GPU smoke 仍关闭；本轮未加载 Qwen。

## 来源质控与分母冻结

全体做 deterministic 结构检查：原文/offset/quotation、身份、完整性、空结果、重复、实体 alias、mask 对应与来源版本。固定 source-only prompt、规则和状态，不根据 E/P、setting 或最终表现删改来源。

人工质控初拟 40 localisation cases：每 corpus 10 个稳定 hash 随机案例，另 20 个覆盖原生实体/谓词/实体对、长短 source、title/abstract、否定、epistemic/conditional lexical flags。报告未覆盖特征，不把词表命中当实际语义标签。之后从这些案例的完整来源 finding 中预先选最多 40 组 decomposition，覆盖单/多句与限定语，约 200 分钟（3–4 小时）。未定位/不完整案例仍计入 availability，不无限补样。未来未标注 observed-positive union 最多另加 10 个 source-only QC 案例，约 50 分钟；不是成千上万条人工标注。

`freeze_after_sampled_qc` 要求固定 sample、完整 source-only reviewer receipt 和无 systematic failure。自动结构检查+抽样质控验收的其余 atoms 明确标 `individually_human_reviewed=false`，不称逐项人工认证。自动去重仅限 exact text；非精确 duplicate group 保持 unavailable，除非另做有限个案审查。系统性遗漏否定、限定语、类别信息或错误 masking 时，停止受影响 scope，记录有界来源规则修正/缩小分析范围；新版本必须在冻结前重过检查，不借此扩成 evaluator benchmark。

## 匹配抽样与估计范围

首选仍是实测成本允许时 full eligible semantic evaluation。reference-positive frame 为 997 BioRED test + 5,673 BC8 pairs；不是 unique findings。备选每 corpus 最多 1,000：按**完整排序的原生 predicate set × native entity-pair types**分层，每非空层先取 min(4,N)，余量按剩余层规模平方根分配，层内 seed13 hash 无放回抽样。最低覆盖超预算就停止并显式修订，不能静默丢 rare strata。BioRED 的 997 对因此全部保留，BC8 抽取 1,000。固定名单匹配所有 24 条件与两种设置。

每记录保留 N_h、n_h、π=n_h/N_h、权重1/π及 corpus/document_id cluster。下游按 Horvitz–Thompson totals 或 Hájek ratio、文档 cluster 处理不确定性；不把 candidate/finding 当独立重复。这里准备设计与权重，不另实现 Stage 7 统计。conditional semantic quality 与总体 retained-information coverage 分开；未生成 assertion 对已知来源 coverage 为0，unknown denominator 保持unknown。

未标注 predicted-positive frame 在所有48个预声明 slot 的终态已收齐后构造：任一条件 observed valid_positive 的无 reference annotation 候选的 union。按 native entity-pair types 每 corpus 最多250、相同分配/纳入概率规则，所有条件仍匹配；不按预测谓词、置信度、好坏或条件表现选样。失败/缺失 slot 显式记录，未观测 positive 且存在失败的候选单列 unknown，不当 gold negative；估计只对该 observed-positive frame 成立。不存在正式预测时只固定规则，不虚构名单。

## 交付与边界

通用实现、synthetic tests、协议进入本分支；真实研究文本、IDs、所有私有清单和报告仅 BP1。报告分别给出 NLI/certainty 获取、环境、sanity、全量提案、Qwen binding、QC、抽样、CPU 实耗、Git 和剩余审批。某 evaluator 的 blocker 不影响另一项已有进度。无 GPU、无完整语料神经运行、无外发通信。
