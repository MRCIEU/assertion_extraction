# 并行语义评价准备

本分支从共同基线 `4fbc65cd2b4adc21ca8563262fbc1c163e67f5ef` 独立开发。交付的是既有方法的来源核验、纯 CPU 数据准备与模型无关接口。**没有完成神经 evaluator 的运行、应用有效性验证或完整语义评价。** 本协议不采用历史 `SCIFACT_ADAPTATION`、旧 Qwen verifier 比较、旧 controller 或其中的训练授权常量；这些旧对象保留用于历史记录。

核验日期：2026-12-03。配置：[`semantic_preparation.json`](../../configs/evaluation/semantic_preparation.json)。本分支所有 execution/acquisition 开关均关闭；未来执行统一进入 Stage 4D 共享账本。

## 1. 文献、实现与直接采用边界

| 方法 | 核验结果与原量纲 | 本项目处理 |
| --- | --- | --- |
| [Pei & Jurgens 2021](https://aclanthology.org/2021.emnlp-main.784/) | 句子整体确定性，以人工 1–6 量表训练 SciBERT 回归器；高分表示措辞更确定，不是事实为真的概率 | 使用发布的 sentence-level checkpoint，保留单一 raw logit；不使用 aspect-level 模型，不转 sigmoid/softmax，不裁剪越界回归值 |
| [Dušek & Kasner 2020](https://aclanthology.org/2020.inlg-1.19/) | RoBERTa-large-MNLI 双向推断，比较三类概率的最大项；原实例判定为 OK、hallucination、omission 或两者，并检查个别事实遗漏 | 采用方向性 NLI 与确定性 verbalisation 思路；本项目按 assertion atoms 汇总支持比例属于应用适配，不冒称原文四分类分数 |
| [Dejl et al. 2026](https://aclanthology.org/2026.findings-acl.1744/) | 原子提取、独立可理解的修订、相关性筛选、蕴含图 SCC 去重及可达性覆盖，得分在 0–1；全文 §3.1、附录 Listings 3/4/6/7 给出流程 | 实现已提供判断结果上的图计算；提取器和 prompt bundle 未固定，执行前失败关闭。换用专门 NLI encoder 是明确适配，不能声称复现论文的 LLM 判断 |

实现证据与固定版本：

- [certainty-estimator](https://github.com/Jiaxin-Pei/certainty-estimator/tree/97a130cdb016039b402b27984276a61c92c9b5a6)，MIT 代码。核查 `certainty_estimator/predict_certainty.py`：输入字符串或字符串列表，输出浮点列表；官方 encode **截断到 60 tokens、右侧 padding 到 60，调用时不传 attention mask**。本接口保留此处理并记录完整 token 数和截断标志。把长句改成 512-token 输入或改 padding/mask 都应另起协议版本，不混作直接采用。检查点 [pedropei/sentence-level-certainty](https://huggingface.co/pedropei/sentence-level-certainty) 的 metadata 未声明独立权重许可；代码 MIT 不能自动当作权重许可已核实。
- [ufal/nlgi_eval](https://github.com/ufal/nlgi_eval/tree/34f304afead25d28c49be6a1cfe6d82bc5e45f29) 是论文明确提供的实现。已检查源码的双向、逐事实检查和 C/N/E 输出；根目录及仓库 metadata 未找到许可证声明，因此**未复制其代码**。检查点 [FacebookAI/roberta-large-mnli](https://huggingface.co/FacebookAI/roberta-large-mnli) model card 声明 MIT。本分支自己实现纯数据接口。使用 tokenizer 原生 pair encoding，并把数值平局标为不可评估，是显式工程适配；不复用旧脚本手工拼特殊 token 的调用。
- Dejl 的 [论文 PDF](https://aclanthology.org/2026.findings-acl.1744.pdf)、[arXiv v2](https://arxiv.org/abs/2510.07926v2)、ACL 页面与 checklist，以及限定标题/作者的公开代码搜索，未定位到可核验的官方实现或代码许可。结论是“未找到”，不是“作者没有代码”。没有伪造仓库或 checkpoint。论文实验使用多个大模型，不能把任意小 NLI checkpoint 写成其官方模型。
- 另外核查 [FActScore 原子分解实现](https://github.com/shmsw25/FActScore/blob/f28272deffcf33efc1f1117d5479c10bb75221a9/factscore/atomic_facts.py)，代码 MIT。它依赖 spaCy、NLTK 和 InstructGPT API，且有下载/外部调用路径；没有导入或执行。它不是 Dejl 完整 pipeline 的替代品，本轮不引入其 API，不新建生物医学“组件分类法”。

`decomposition_request` 要求既有实现的模型 revision 和完整 prompt bundle SHA；`validate_atomic_source` 要求修订状态、source spans、decomposition ID 与 1–5 relevance 分数。默认阈值 3.5 来自 Dejl 附录。原始未筛选 atoms、排除原因与完整判断必须另存私有 ledger，不能只保存最终比例。尚未确定的 prompt/checkpoint 保留 `null`，不会臆造执行细节。

## 2. 来源结构与有限定位方案

复用 `data.py` 的 prepared 文档/实体结构和 `sentences.py` 的固定规则分句。BioRED/BC8 是文档级关系，不能默认每条关系都有单句证据；BC8 原始结构与关系范围见[语料原论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11315767/)。本轮实际可用的冻结输入包含 BioRED prepared 文件；BC8 prepared 目录未在这次指定输入根下发现，待 Stage 4A 交付，未全盘搜索或重复恢复大归档。

| 输入 | 必需字段 | 处理 |
| --- | --- | --- |
| `documents.jsonl` | document_id、split、text、title_char_end、abstract_char_start、separator | 保留拼接后的原始字符，不做 Unicode/空白重写；offset 为 Python Unicode code point、左闭右开 |
| `entities.jsonl` | document_id、mention_id、char_start/end、text | 每个 mention 精确回取；重复出现和 composite ID 的多个对应关系保留；不把同一 surface 的不同出现合并 |
| `candidates.parquet` | candidate_id、document_id、split、mention_ids_1/2 | 使用固定候选表；检索流程不读 gold/predicted relation；不改候选选择规则 |
| BC8 PubTator → prepared | title、abstract、实体 span、文档关系与独立 Subject notes | 由既有数据准备流程提供；Subject 元数据不被解析为新关系。必须先通过上游拼接及 offset 校验 |

`prepare_source_inventory` 输出命名空间包含 corpus、source version、document content hash 的 sentence IDs；另保留原 document/candidate/mention 对应。相同句子文字可复用一次 certainty 输入，但所有 occurrence 都保留。

有限检索固定为：所有双目标共现句、最短跨句区间（并列最短全部保留）、固定各一邻句，以及全文回退。**这些只是 potential passages**，无论单句还是跨句都不赋支持标签。多个可用区间标为 ambiguous retrieval；缺少 mention 保留 unavailable；没有被静默丢弃的候选。

后续定位只需一次受限、关系类别无关的命名实体对查询：“来源对这两个实体的关系陈述了什么？”不根据 E/P 条件或 gold/predicted predicate 选择最好证据。未来获批 locator 应遍历全文并返回所有相关 finding，包含否定和不确定陈述；无结果时保留 not_found/ambiguous/unavailable。`accept_localised_finding` 逐段要求原文 quotation 与 offset **完全相等**，支持不连续和多句 finding。字符检查只是结构检查，不证明它支持任何关系。跨句/指代不能解决时保留不可评估，不扩展为独立 evidence-localisation 研究。

本轮只建立 train/dev 清单。BioRED test、BC8 需要上游 schema 验收后显式开启 held-out inventory；不用于调整本协议。脚本不加载 tokenizer 或模型。

## 3. 确定性接口与存储

`certainty_requests(sentences)` 返回 deduplicated requests 和 occurrence links；key 绑定原文和完整固定预处理协议。`certainty_encoding(text, tokenizer)` 只接受调用方显式传入的 tokenizer，不下载任何东西。`certainty_result` 验证一个有限 raw scalar，保留越界值及截断标志。模型执行器未来必须 offline、eval、no-grad，输出一个 regression logit，不调用默认 text-classification pipeline 的概率处理。

`finding_certainty_links` 仅在定位后关联原句，**不取平均、最小值或最大值作为关系确定性**。单句中仍可能有多条不同确定性的陈述，因此即使只有一个句子也只报告 sentence-level covariate。多句 finding 保留多条句子分数；无法定位时没有 finding certainty。标题和其他句子可以进入清单，但不能仅因进入清单就被称作 finding。

## 4. 支持与完整性

`support_pair_plan` 以定位 spans 的完整连续覆盖区间为 premise，保留中间上下文；以每条 assertion atom 为 hypothesis。没有定位则不给模型请求。`nli_encoding` 对完整 pair 计长；超过 512（含特殊 tokens）记为 unassessable_context，**不截断、不临时换模型**。批量执行仍需独立批准。

`nli_result` 保留 entailment/neutral/contradiction 概率及标签。`assertion_support` 汇总支持的 assertion propositions 比例；neutral 和 contradiction 单列。未返回的 atom 判定留在分母，完整得分置空并给上下界。不存在 assertion 时 support 为 null，不是 0 或 1。

`atomic_pair_plan` 准备 source↔assertion 与 source↔source 判断，不增加 assertion↔assertion。`graph_completeness` 对已提供的 entailment graph 按论文进行 SCC 合并，计算 assertion 到 source component 的可达覆盖并列出遗漏 basis。保留所有 neutral/contradiction 结果；缺边或 unknown 时得分为空，不把漏算当 neutral。无相关 source proposition 时分母为 0、得分 null；有来源但没有 assertion 时已知信息保留为 0。

这是测量相对于已定位来源的文本信息，不是生物学真值；原子分解也不能被仅凭字符对齐认证为语义正确。Dejl 原 LLM atom judgment 与这里拟议的 RoBERTa application protocol 不等同，未经应用 sanity smoke 不宣称有效。

## 5. Stage 4A assertion verbalisation 合约

`verbalise_schema_assertion(a_surface, b_surface, output, schema)` 接受 joint output 的三个键 `entity_a_type`、`entity_b_type`、`relations`。schema 必须 `status=accepted`，有 schema_version；每个 entity class 需要 name、definition、definition_source、kind；每个 positive predicate 需要 accepted definition、来源和仅含 `{a}`/`{b}` 的审核过模板。

| 字段 | 行为 |
| --- | --- |
| Entity identity | 原文可读 surface，A/B 顺序继承上游固定 candidate；规范化 IDs 留在私有关联表，不写入 NLI 文本 |
| Biomedical category | 输出独立分类陈述与 definition/provenance；不会把外部类别定义加入 source premise |
| Generic E0 | 保留接口值，不添加有生物学区分能力的 typing proposition |
| Operational residual | 明确是 schema 路由结果，保留 verbalised ledger 字段，排除出“来源生物学陈述支持”的 atom 分母，并报告这种排除 |
| Predicate | 严格使用最终 schema 的意义和模板；无模板/未解决含义直接报错，不根据标签猜测。Association 不能被模板写成 causation |
| Empty relations | 不生成 positive assertion；不对不存在的 assertion 计算 support |

同一 renderer 用于 reference 与 predicted assertions，条件名和模型名不影响文本。多个 relation 按标签稳定排序；改 definition/template 会改变 schema hash。旧 `verbalise` 保留，**不会用旧模板作为新 schema 的静默 fallback**。源文未表达的外部类型可以得到 neutral，但这不说明外部概念分类错误；需同时保留 category provenance 与相应 atom 结果。最终 predicate 含义的科学验收由 Stage 4A 完成，本分支不替其批准。

## 6. Population、ledger、cache

`adapt_prediction_ledger` 要求调用方提供显式 nested field_paths 和 status_values，不猜测 Stage 4A 尚未稳定的字段名。规范行：

```json
{"candidate_id":"synthetic-c","condition_id":"synthetic-E0P0","source_version":"synthetic-source","schema_hash":"synthetic-schema","prediction_id":"synthetic-p","status":"valid","relations":["synthetic-associated"]}
```

此示例仅为接口说明，不是正式预测。prediction_id 必须能回连 Stage 4A 含运行、模型、commit、request hash 的完整私有 ledger。expected population 每个 candidate/condition 都有 source_version 与 schema_hash；缺行补 missing，重复 retry/来源不符报错，由上游先解决。invalid/failed、有效空预测、reference findings、没有 reference annotation 的预测正例均保留。matching 只表示候选/finding 对应，**不宣称语义正确或等同于 exact-label match**。

`evaluation_population` 不用 gold-positive filter 决定哪些预测可评价。reference finding 缺失不使预测正例失去 source-localisation 机会。完整性需固定所有 eligible reference findings 的来源分母：matched-only conditional completeness 与包括漏预测的 available-finding coverage 分开。未知来源分母单列，此时 overall_information_coverage 为 null，不填造零分或声称覆盖所有文档信息。`coverage_summary` 每次只接收一个条件；缺 assertion 的已知来源分母贡献 0。

| Cache stage | 键中绑定的科学输入 | 不用于重复计费的标签 |
| --- | --- | --- |
| Localisation | 文档内容/source version、两个 mention 集、定位与分句版本 | E/P、模型条件名 |
| Sentence certainty | 精确句子文字、检查点 revision、60-token 预处理 | 文档 occurrence、E/P |
| Source atoms | source identity、文字、固定 relevance query、提取器与完整 prompts | E/P、predicted predicate |
| Assertion | entity surfaces、类别/谓词定义、renderer version | reference/prediction 来源标记 |
| NLI | 精确 premise/hypothesis、方向、checkpoint、输入协议 | 条件名、重复 candidate linkage |

`MeasurementCache` 使用 SQLite 主键事务；相同 key 内容不一致时报错，不覆盖。研究 text、IDs、atoms、findings、缓存和结果都只落在获批存储，不能入 Git。缓存内容复用并不合并不同 occurrence 的研究单位。协议或提示改变须更换 key；失败和未批准任务不得标为成功 cache hit。

## 7. 资源准备与 Stage 4D 交接

以下权重尺寸来自 Hugging Face **metadata**，不是已下载资产。SHA/revision 见 JSON 配置。

| 组件 | 大小/计算方式 | 后续容量建议（未实测） |
| --- | --- | --- |
| Sentence certainty | `pytorch_model.bin` 439,766,281 bytes，约 0.44 GB | 可先批准小 CPU smoke；拟 4–8 GiB RAM，小 batch；GPU 非必需 |
| RoBERTa-large-MNLI | safetensors 1,425,698,116 bytes，约 1.43 GB | 可先 CPU smoke 或统一账本下单 GPU；拟 8–16 GiB RAM、batch 1，GPU 若采用先预留 8 GiB 以上显存，再实测 |
| Atom extraction/revision/relevance | Dejl 未发布可核验专用 checkpoint；论文使用通用 LLM | 未选择新模型、未声称已有权重。通用 BF16 的权重下界估算为参数数×2 bytes：8B≈16 GB、20B≈40 GB，另加 KV/activation/运行时；这不是其已用量化模型的实际尺寸 |

容量只是规划，不是 BP1 GPU 型号可用性、吞吐或 GPU-hour 承诺。若拟复用 Stage 4A 的 Qwen 作分解器，也属于**另外批准的评价用途及方法适配**，不能从分类任务权限自动继承。

对于每个固定 source finding 的 C 个 source atoms 和多个唯一 assertion variants 的 R_j 个 atoms，缓存 source↔source 后的图 pair 数上界为 `C*(C-1) + 2*C*sum(R_j)`；完整 finding→assertion 支持另需 `sum(R_j)`。certainty 只按唯一句子计一次。提取、修订、相关性查询/token 数另计，不能用 NLI pair 数当完整费用。`resource_handoff` 输出这些计数、execution_enabled=false、GPU hours=null、concurrency=1，所有未来 GPU 请求须经 **Stage 4D reservation → approved bounded execution → reconciliation**。本分支没有 sbatch/neural dispatcher，不维护第二套预算。

正式执行仍缺：权重获取批准、certainty 权重许可确认、固定既有分解实现/完整 prompts/checkpoint、最终 Stage 4A schema与 ledger field binding、BC8获批 prepared 输入、完整 token/workload 清单、bounded smoke 后的吞吐/内存证据，以及 Stage 4D 授权与资源保留。

## 8. 验证、运行方式与交付边界

合成测试覆盖 offset、跨句与不连续 finding、重复 source text、外部类型/operational residual、Association verbalisation、hedging/negation 的**手工指定 NLI labels**、SCC 等价去重、传递蕴含、unknown/contradiction 区别、缺预测、未标注预测正例、整体与条件完整性、旧 hash 兼容、缓存冲突、超长输入拒绝及资源交接。

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -m unittest discover -s tests -p test_semantic_evaluation_preparation.py
```

这些测试只证明接口和给定判定上的计算行为；没有证明某模型能正确区分生物医学否定、关联/因果或不确定性。未来获批的最小神经 sanity smoke 应使用相同 synthetic cases 检查原始输出量纲、标签映射、identity/negation/hedge/dose-omission/cross-sentence 样例与 token 边界，**不拟合阈值、不重训、不开展 evaluator 比较 benchmark**；失败即暂停该测量用途。

CPU 清单入口（参数值由私有部署配置提供，不在 public repo 存放研究路径）：

```bash
PYTHONPATH=src python scripts/prepare_semantic_inventory.py \
  --prepared "$prepared_input" --corpus biored --source-version "$frozen_release" \
  --splits train dev --approved-output-root "$approved_root" --output "$new_run_dir"
```

输出目录必须新建且在代码 checkout 外。入口只依赖 stdlib + 已安装 PyArrow；句子/mention/candidate ledger、去重 certainty 请求、summary、中文报告全部写在 approved root。它不恢复 archive、不下载或导入模型、不提交 GPU。实际数据完成状态与本代码测试独立记录在 BP1 交付报告中。

本次交付：文献与实现核验、来源/句子清单与定位验证、确定性接口、原子支持接口、SCC 完整性计算、final-schema renderer、population/缓存及 Stage 4D resource handoff。未完成项准确保留为上游或后续获批执行依赖，不以 synthetic 检查代替真实模型验证。
