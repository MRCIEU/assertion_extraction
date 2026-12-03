# Stage 6A：语义与认识论评价操作准备

共同基线：`9628b3ebfd02000ca0fa5a542fb9a0f39caa29bc`。独立分支：`review/stage6-semantic-execution-preparation`；不合并其他分支。保留 Stage 4E/4I 的 source inventory、verbalisation、prediction adapter 和 SQLite cache；不改变抽取任务、层级或主 Qwen 实验。核验日期：2026-12-03。

**交付状态：操作接口及禁用提案已准备；evaluator 获取/执行仍有明确 blocker。** Certainty 权重使用许可未解决，机构传输方式尚需经认证的当前政策确认；其 `.bin` 还需要兼容的安全加载环境。未来 Qwen 语义 smoke 需要把本次 method-specific parser 绑定到现有 Stage 4D/4R 执行桥，不能直接使用 joint-extraction parser。本阶段不声称神经评价已验证，也不启动完整评价。

## 1. 固定方法及复现边界

采用 [Pei & Jurgens 2021](https://aclanthology.org/2021.emnlp-main.784/) sentence-level certainty；[Dušek & Kasner 2020](https://aclanthology.org/2020.inlg-1.19/) 的方向性 NLI 思路；[Dejl et al. 2026](https://aclanthology.org/2026.findings-acl.1744/) 的固定来源原子事实召回。确定性保留发布模型的量纲和预处理；逐命题 factual precision、简化 atomic recall、Qwen 分解和实体身份遮蔽均明确属于本应用适配，不是原论文完整复现。不训练 evaluator，不比较模型，不引入 composite 分数。

原 `ATOM_PROTOCOL` 和 SCC/reachability 实现完整保留为可选历史路径。主路径是 `ATOMIC_RECALL_PROTOCOL`，不调用图构建，也不采用论文 relevance 分数阈值。所有完整协议和 prompt 文本见 [`semantic_operational_protocol.json`](../../configs/evaluation/semantic_operational_protocol.json)。

## 2. 获取、版本与许可

精确文件大小、Git blob SHA-1/LFS SHA-256 和 allowlist 见 [`semantic_acquisition.disabled.json`](../../configs/evaluation/semantic_acquisition.disabled.json)。这是公开 metadata 审计，不是已下载快照。

| evaluator | 固定 revision | 权重文件和字节 | 权重使用依据 |
| --- | --- | --- | --- |
| `pedropei/sentence-level-certainty` | `57bb19e0804a77689ca02f2b1d408d162413cdc2` | `pytorch_model.bin`，439,766,281 | 模型仓库没有 model card/明确权重许可；未视为已获许可 |
| `FacebookAI/roberta-large-mnli` | `2a8f12d27941090092df78e4ba6f0928eb5eac98` | `model.safetensors`，1,425,698,116 | 固定模型 metadata/model card 声明 MIT |

两个权重共 **1,865,464,397 bytes**；包括 allowlist 中所需 tokenizer/config 后为 **1,868,405,206 bytes**。提议 ceiling **2,500,000,000 bytes**。不取 TF/Flax 或第二份 PyTorch NLI 权重，不取 aspect certainty，不取替代 NLI 或新 LLM。certainty 的未合并 safetensors PR 不属于固定 revision，不静默替换。

[官方 certainty predictor](https://github.com/Jiaxin-Pei/certainty-estimator/blob/97a130cdb016039b402b27984276a61c92c9b5a6/certainty_estimator/predict_certainty.py) 的 SHA-256 是 `c0276b42db2a3a700641da60b50d67b3ac0ccec96adf7260974f6ee8e9a66d0d`；仓库代码 MIT 不能自动扩展为外部 Hub 权重许可。检查 [模型页面](https://huggingface.co/pedropei/sentence-level-certainty)、文件 metadata、公开 discussions 和官方仓库 issues 后，仍未找到明确权重使用依据。建议研究者向发布者确认该具体 revision 的权重许可或取得书面研究用途许可；本次没有发消息或下载权重。

NLI 使用[固定模型版本](https://huggingface.co/FacebookAI/roberta-large-mnli/tree/2a8f12d27941090092df78e4ba6f0928eb5eac98)，tokenizer 与模型同 revision，原生 pair encoding，映射为 `0=contradiction, 1=neutral, 2=entailment`，总长上限 512，不截断。`ufal/nlgi_eval` 的代码许可未定位，不复制其实现；本仓库已有独立接口继续使用。

机构方面，既有传输文档快照实际是 CAS 登录页，不能据此宣称传输政策核验通过。[公开 HPC usage policy](https://www.bristol.ac.uk/acrc/high-performance-computing/hpc-systems-policy/hpc-usage-policy/)要求计算工作进入调度分配。获取前仍须确认经认证的传输路径、配额、存储和该次 2.5 GB 范围授权。仅在明确的已有准备缓存位置检查可复用 evaluator，不声称扫描了所有用户目录。所有研究文本及结果留在 BP1。

## 3. 确定性实现与 CPU sanity

`semantic_evaluation.certainty_encoding/certainty_result/run_encoder_cpu` 保留 60-token 截断、右侧 pad 到 60、**不传 attention mask**、单一 raw regression scalar、人工 1–6 量表解释和越界值。记录完整句子 token 数、truncated、耗时和 Linux peak RSS；不 clip、归一化、sigmoid 或解释为真值概率。CPU batch 固定为 1，是有界执行设置；预处理及模型输入语义与官方 predictor 相同。

入口：`scripts/run_semantic_cpu.py --manifest /ABSOLUTE/APPROVED/manifest.json`。默认拒绝禁用 manifest。启用前须绑定计划、精确输入、取得的文件哈希、许可/传输状态、环境版本、到期时间、CPU 分配和限额；模型只从本地加载，`trust_remote_code=False`、`weights_only=True`、CPU FP32、eval/no-grad。没有自动下载、GPU fallback、scheduler dispatcher 或自动处理全清单。

初始 certainty workload 是 [`certainty_sanity.synthetic.json`](../../configs/evaluation/certainty_sanity.synthetic.json) 的 8 个固定 synthetic 句子，覆盖直接、hedged、uncertain、negated、conditional、attribution 和两种长句。提案：2 CPU、8 GiB、20 分钟、batch 1、最多 480 个 pad 后输入 tokens。原始完整长度和真实截断标志须获取 tokenizer 后测量，不假装已经测得。sanity 只检查格式、量纲、有限输出、长度和解释；不要求指定精确分数、不拟合阈值、不评价准确率。全量去重句子需另行执行批准和接受的 sanity 结果身份。

现有 Qwen 环境是 Torch 2.5.1。[Transformers 4.56.1 的安全加载检查](https://github.com/huggingface/transformers/blob/v4.56.1/src/transformers/utils/import_utils.py)对 `.bin` 要求 Torch 至少 2.6；不绕过它，不改共享环境，不在本阶段加载/转换权重。应在获批的独立 CPU 环境中固定精确兼容版本，再运行 sanity。

## 4. Finding localisation

`source_identification.pair_localisation_request` 通过字段 allowlist 构造输入：原 title/abstract 拼接文本、section 边界、两个实体身份及全部精确 mention offsets/surfaces。gold/predicted predicate、E/P、learning setting、正确性、最终 prediction 均不进入 prompt。完整 instruction 和输出合同固定为 `pair-localisation/1`，base Qwen revision 与主模型一致，adapter=`none`、seed 13、thinking=false、greedy、输出最多 2048 tokens。

返回多个 finding，每个 finding 可含单句、多句或不连续 spans；保留否定和不确定性。`located/not_found` 要求 complete=true；`ambiguous/unavailable` 保留不可用状态，ambiguous 的结构可验证结果仅为 provisional。重复 JSON key、额外字段、截断生成、重复 finding、越界/重叠/错误 quotations 均拒绝或标为 incomplete。offset 正确不证明相关性或语义正确；co-occurrence 从不自动当作 finding。

私有未来 smoke 固定 8 个 BioRED train/dev 候选：每 split 正/负各取短/长 source，选择不读正式预测；实际 Qwen template tokens 在 CPU 上计量。库存 passage 仅用于 correspondence 检查，不再生成整个 source inventory，不把 gold-positive pair 直接称为 unique finding。

## 5. 原子分解

核查 Dejl 论文 §3.1、附录 Listings 3/4/6：原流程分别抽取、修订和筛选，并使用图关系。本适配合并为一个简洁 source-only prompt，保存独立可理解的事实、否定、epistemic qualification、归因、条件与 context，不增加外部事实。Qwen base revision、prompt bundle hash、JSON schema、parser、输出上限均固定；不用研究 LoRA、外部 API 或新模型。

`atomic_recall_requests` 对每个已完整定位的 finding 准备一次请求，正文只作必要指代消解，所有条件复用同一来源。每个 atom 保存原文 quotes/offsets、实体在 atom 中的对应及 component。精确重复自动合并；`duplicate_of` 指向前项并保留全部 occurrence，语义重复分组和内容保真须做**不看实验条件/预测的来源审查**，然后 `freeze_atomic_reference` 固定分母。字符检查不能认证“原子性”或语义等价，未审查结果不进入冻结分母。空、歧义或不完整分解保留 unavailable，不伪造零分。

初始分解 smoke 是 4 个手工构造的 synthetic finding，覆盖否定、hedging、条件和跨句。其精确 Qwen tokens 可在准备阶段计量。正式来源分解请求数须等待实际 localisation，不能把 6,670 candidate pairs 当作已知 finding 数。

## 6. 支持和完整性

`operational_assertions` 复用 frozen-schema renderer，分别产生 category 和 relation propositions。支持：原 finding 的完整 source interval 是 premise，assertion proposition 是 hypothesis。原文不追加 ontology definitions；operational residual routing 保留 exclusion record，不进 biological proposition denominator；generic identity 也不冒充生物学事实。`operational_support_plan` 即使 localisation 不可用，仍保留全部应评价的 proposition identities。

完整性：每个冻结 source atom 为 hypothesis，确定性 verbalised assertion 为 premise。主 atomic recall 的请求使用下节身份遮蔽视图，named-input 结果单独作为 recoverability diagnostic。不是 SCC 的直接复现。`score_semantic_pairs` 根据精确 cache key 读取三类概率，保留标签和 component；unknown、missing、超长 pair 不被删除。完整判断才返回比例，否则 score=null 并保留可计算上下界。

没有 assertion：support=null；已知 eligible source denominator 在 overall coverage 中贡献 0 retained information。`atomic_coverage_summary` 将 conditional completeness 与 overall coverage 分开；unknown source denominator 和 unknown NLI judgments 都使对应整体分数留空，并报告 availability/bounds。禁止用仅 assessable 的子集冒充完整总体。

## 7. 显式信息、逻辑继承和外部知识

主 completeness 对 target identities 使用 `Entity A/B` 的确定性 renderer，source atom 仅依据已验证的 alias/offset 对应替换，保留其余语义。遗漏/歧义对应则 primary pair 不可评估，仍在分母。named pair 单独保存，不能用其 entailment 覆盖 primary unknown。

`category_representation` 只允许 exact category 或 frozen parent-chain 的单向逻辑继承；coarse 不推导 refined，实体名存在不授予细分类。category support 与 relation support 分开。遮蔽仅降低外部名称知识泄漏，不证明 NLI 有效；必要的化学/上下文知识仍可能影响判断。模型对受控案例的真实行为待获批 sanity，不能由 synthetic judgments 声称已解决。

[`nli_sanity.synthetic.json`](../../configs/evaluation/nli_sanity.synthetic.json) 固定 10 对输入，覆盖同义/identity、否定、hedging、association→causation、条件遗漏、粗细表示和 named/masked 外部知识。手工标签是测试意图，不是测得的模型准确率或新 benchmark。

## 8. Population 与匹配抽样

先核验 final accepted population 和既有 source/mention/sentence correspondence。reference-positive eligible pairs 是 BioRED test 997、BC8 5,673，共 6,670；它们还不是 unique findings。首先对这些候选定位一次；正式预测存在后，加入所有条件/学习设置中任一 predicted-positive 而无 reference annotation 的候选。不可定位的 positive prediction 仍保留 availability 状态，不因困难而排除。

推荐 cost 可接受时 full eligible population。成本判断只用未来测得的执行工作量，不看条件表现。固定备选是在**完整 final candidate population**内，按 `semantic-sample/1`、seed 13、corpus、candidate ID 的 SHA-256 排序，各 corpus 取前 1,000 个候选；在预测前冻结这份名单，后续与 reference/predicted-positive union 相交。所有 E/P 和 learning settings 使用同一名单。抽样结果不直接推广成全总体分数，必须报告 inclusion 和可用分母。

## 9. Cache、实际工作量和统一账本

沿用 `MeasurementCache`，不建立第二套缓存系统。localisation、fixed finding decomposition、exact certainty text、等价 verbalised assertion 和 exact NLI pair 按完整科学输入/协议 identity 去重；scientific occurrence 独立链接。`actual_semantic_workload` 计算已提供请求的唯一数和实际 tokenizer 计数；未来尚不存在的输入为 null，不填 0 或假装测量。

BP1 准备脚本输出 existing inventory hash audit、final population/fallback manifest、去重 certainty 与 reference-positive localisation requests、实际 Qwen token counts、8 个 real localisation/4 个 synthetic decomposition smoke，以及 Stage 4D-compatible `resource-task-v1` / `resource-tokens-v1`。没有神经输出，512 expected output tokens 仅为规划假设；2048/request 是上限。

每个未来 Qwen smoke 初拟一块与既有 inference profile 对应的 GPU、20 分钟；两个提案最多合计 2,400 GPU-seconds，但**不是新语义预算或已批准额度**。精确型别/CPU/RAM/profile hash、总项目剩余额度、runtime parser 和 approval 必须经 Stage 4D/4R 同一个 canonical ledger 的 reserve→intent→claim→reconcile。此分支不含 GPU dispatcher，不自动生成 sbatch，不复用抽取任务授权。实际 findings/atoms/predictions 未出现前，正式 decomposition/NLI unique counts 和成本留空。

## 10. 禁用执行提案

[`semantic_cpu_sanity.disabled.json`](../../configs/evaluation/semantic_cpu_sanity.disabled.json)：certainty 8 请求/8 GiB、NLI 10 请求/12 GiB，均 2 CPU、20 分钟、batch 1、zero GPU。NLI 最多 5,120 输入 tokens 是输入上限，不是已测完整 pair 长度。超过 512 的 pair 留 unassessable，不截断。全部开关关闭，环境 placeholders 不能执行。

私有 Qwen smoke proposal 绑定实际 requests/tokens，明确 base adapter 和 parser。真实来源 decomposition 需 localisation 输出，未来 full population 也不自动启动。没有 acquisition 或 neural execution authority 被继承。

## 11. 剩余审批和 blocker

1. Certainty 权重的精确许可/研究用途依据；公开仓库代码 MIT 不是充分证明。
2. 机构当前传输方式/配额确认，以及仅两模型、合计不超过 2.5 GB 的明确 acquisition approval。
3. 独立安全 CPU 环境的固定版本及每个 neural sanity 的输入、资产、资源和到期审批；不修改共享 Qwen 环境。
4. 接受 CPU sanity 的功能/解释检查后，另批全句子清单；无 GPU 自动分配。
5. Qwen localisation/decomposition 的 method-specific runtime binding、同一资源账本及具体 GPU smoke approval；不把本准备当成授权。
6. 实际 source findings、source-only atom review 和 formal predictions 尚未产生的工作量待后续记录，不虚报 full evaluation readiness。

## 12. 验证与私有交付

`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_semantic*.py'`。覆盖输出严格解析、源文/mention 对应、multiple findings、假阳性纳入、匹配抽样、固定分母、missing/unknown、空 assertion、否定/限定语保留、name masking、category parent direction、cache conflict、获取 allowlist 和禁用执行 gate。神经判定均为 synthetic，不能推导 evaluator accuracy。

`scripts/prepare_semantic_operations.py --config /PRIVATE/config.json` 只在 CPU allocation 运行，复用本地已验证 Qwen tokenizer；不构建任何神经模型、不下载权重、也不读另一个 session 的正式抽取结果。实际检查数量、hash 和测试日志保留于 BP1 的 Stage 6A 报告。

## 13. Git 与交付边界

只发布通用 code、synthetic fixtures、禁用模板和本文档。研究句子、候选/类别 inventory、请求、私有 profile 和结果留在 BP1。使用 FreddieTree 和已核验的 repository-local email，无 AI co-author trailer；不合并 main 或其他并行分支。最终 commit 和实际验证结果由该次私有交付报告记录。
