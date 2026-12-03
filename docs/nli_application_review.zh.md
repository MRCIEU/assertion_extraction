# Stage 6B：定向 NLI 应用复核与一次性后续提案

审阅日期：2026-12-03。基线提交：`bf1e0801e365c13a3eaa18bb3fe1b227b49c5097`。
本文仅含公开文献、通用方法和新建 synthetic 例子；逐例实测输出及原始失败收据不发布。

## 结论与解释边界

**唯一有条件推荐进一步申请的候选是 MultiVerS 的原论文 SciFact checkpoint（`scifact`，不是事后挑选的其他变体）。这不是已验收的替代模型。** 依据是其科学主张—给定证据任务、三类标签及公开本地代码，与本研究的方向性支持判断较接近；不是对本项目已知十例表现的预测。权重许可、固定资产身份、安全 CPU 加载和适用性检查仍是前置条件。目前不恢复任何全量 NLI support 或 atomic recall 测量。

错误类型应分别解释：

- 关联陈述被判断为蕴含因果陈述属于 false entailment。若用作来源→断言支持，会错误增加支持分子；若相同误判发生在断言→来源原子的 recall 方向，会错误增加覆盖分子。单个前向案例并不证明反向已经实测失败，但足以触发既定应用停止规则。
- 预期 neutral 而输出 contradiction，属于三类语义分歧。对以 E 为覆盖条件的计数，这两者都不提供覆盖，不等同于 false entailment；但 contradiction 比 neutral 声称更强，不能据此报告来源明确反驳。三概率仍须原样保留，不能把 C 重编码成 N，或声称概率质量已校准。
- 原十例、原预期标签、解释协议及失败决定保持不变。尤其不事后改写含 `only` / `always` 的旧条件例；这类限定词可能引出作用域或语用争议，未来用另立的明确条件例辨别，不以重标旧例消除失败。
- 十例是发现应用风险的有限检查，不是总体错误率估计；一个 checkpoint 的失败不构成对所有 entailment 方法的否定。

## 一次定向比较

筛选范围止于以下五条直接相关路线，并以原论文、作者仓库和模型卡核对。不是系统综述，也不宣称穷尽全部模型。优先同行评议及可复现本地资产；“未找到明确权重许可/任务 checkpoint”仅指本轮审阅的作者来源，不等于证明其不存在。代码、数据集和权重的许可分别报告。CPU 可行性均为架构判断，未测速度或内存。

| 方法与原始任务 | 训练/评价领域、标签 | 资产与精确许可状态 | 规模与 CPU 判断 | 对本任务的证据、差异和名称知识风险 |
| --- | --- | --- | --- | --- |
| **MultiVerS–SciFact**；Wadden 等，Findings NAACL 2022；科学主张核验与 rationale 识别 [1–3] | S2ORC 科学预训练；FEVER + PubMedQA/Evidence Inference 弱监督，再 SciFact 微调；论文另评 HealthVer、COVIDFact。SciFact 为 SUPPORTS / REFUTES / NEI；代码输出 `SUPPORT` / `CONTRADICT` / `NEI`。 | 作者提供 `scifact.ckpt`，代码 **MIT**。checkpoint 位于外部 S3 `latest` 路径；本轮未找到明确覆盖该外部权重的独立许可声明，**权重许可待确认**。代码审阅固定到 `a6ce033f0e17ae38c1f102eae1ee4ca213fbbe2e`，此值不是权重哈希。 | 论文报告约 **440M**；FP32 参数约 1.76 GB，仅为参数估计，不是文件大小或运行内存。少量短输入 CPU 推断在架构上合理；官方入口写死 CUDA，不能称开箱即用。 | 最接近生物医学证据→主张，论文有科学核验实证；没有证明因果/模态/条件诊断已通过。原任务含全文上下文与证据筛选，NEI 含未检索到相关证据，不完全等于精细 NLI neutral；反向原子 recall 是额外迁移。预训练及引用主张可含实体事实，**不免疫名称知识泄漏**。 |
| **BioNLI 上的 PubMedBERT / BioLinkBERT**；Bastan 等，Findings EMNLP 2022 [4] | 生物医学摘要的实验前提与机制结论；实体替换、否定、词汇和生成式扰动。论文实际分类器是**二类** consistent / inconsistent，并非 C/N/E 三类。 | 作者数据声明 **CC BY 4.0**；该许可不代表任何模型权重许可。公开目录有训练/预测源码，本轮未定位可核验的作者微调 checkpoint 及其权重许可。基础 encoder 不能冒充 BioNLI 微调模型。 | base encoder 量级约 **110M**，短输入 CPU 原理上较轻；没有任务权重不能执行。 | 对实体角色、机制和近义扰动直接相关；论文报告困难扰动及相似实体名称仍会混淆。二类标签不能保留 C/N 差异；未建立 epistemic/条件遗漏的可靠性。不能为采用它而新训练或自行补造标签。 |
| **SciFive-large-Pubmed_PMC-MedNLI**；Phan 等 2021 预印本，任务来自 Romanov & Shivade，EMNLP 2018；Adams 等，MLHC 2023 做临床 faithfulness 元评价 [5–8] | C4+PubMed+PMC 预训练、MedNLI 微调；MedNLI 为临床病史→临床推断，输出 C/N/E 标签文本。 | 作者 HF checkpoint `razent/SciFive-large-Pubmed_PMC-MedNLI`，当前 revision `99fffdb01c4d30f6289090ae2d2ce4f5b7bc4970`；代码 **MIT**，HF card/API 无 `license` 声明，**独立权重许可未明确**。列有 `.bin` 和 TF 格式；本轮均未获取。SciFive 原稿未核实同行评议发表，不能把排版模板当期刊接收证据。 | 原稿 large 规模 **770M**，约 3.08 GB FP32 参数估计；encoder–decoder CPU 标签生成比单 encoder 更重，未测吞吐。 | 有 MedNLI 实证，并被同行评议的临床摘要研究实际采用。但病史推断会利用医学知识，且临床→文献机制、生成标签→三概率接口均有差距。高临床准确率不证明保留来源限定语；名称和疾病常识可能形成非来源支持。 |
| **PlainQAFact**；You & Guo，Journal of Biomedical Informatics 2026 [9–10] | 生物医学通俗摘要；先分来源简化/额外解释，再 QA 一致性评分，额外解释可检索 Textbooks/StatPearls；不是 C/N/E。 | 作者代码 **Apache-2.0**；`uzw/bart-large-question-generation` 模型卡 **Apache-2.0**；Llama-3.1-8B-Instruct 为 **Llama 3.1 Community License Agreement**。另有分类器和 QA 资产；整套组件权重许可/版本未逐一验收，不宣称统一 Apache 许可。 | 默认包含 **8B** Llama、约 **0.4B** BART 和其他组件；不是当前小型 CPU 检查可直接替换的单模型。 | 生物医学科学摘要的一致性实证相关；但允许外部解释知识正是本研究必须与显式来源信息分开的部分。外部知识补足是设计目的，不应进入本项目的来源支持或固定原子分母。改成纯来源版本需另行方法开发，因此不推荐。 |
| **Three-Step Exaggeration Detection**；Patro & Baruah，EACL 2021 [11] | 健康科学论文与新闻/新闻稿：抽取关系短语、判断强度、比较夸大/弱化；含相关、可能因果、因果等强度。 | 论文链接代码短网址，本轮未能解析；未核实作者任务权重、固定版本或权重许可。不能用通用 BERT 许可替代这些缺项。 | BERT-base 关系短语标注加传统分类器，encoder 约 **110M** 量级；若资产齐全，CPU 技术上较轻。 | 直接说明因果强度是专门的测量问题；但强度差不是完整方向性蕴含，不能覆盖实体类别、遗漏条件和全部原子信息。关系短语路线减少对实体知识的直接依赖，却仍可能忽略参与者和条件；**不作为额外纠错器或组合指标接入**。 |

MedNLI 的原始任务论文是同行评议证据，SciFive 模型原稿是预印本，两者不混写。临床 faithfulness 元评价还提示：领域预训练并不自动保证来源忠实度，最小充分来源上下文和复制偏差都影响测量 [8]。本轮没有找到上述任一候选同时证明因果、认识限定、条件遗漏、类别继承和名称遮蔽全部可靠；这一证据缺口需要有限应用检查，不能靠论文总分替代。

## 唯一候选的有限适配边界

选择 MultiVerS 的原论文 `scifact`，不在 `scifact_10`、HealthVer、COVIDFact 等权重之间试分择优。作者训练说明指出不同 SciFact 负采样版本存在差异；这里预先固定论文版本，后续若无法唯一识别则停止，不按本项目结果换版本。

若将来获准，**来源固定，不运行检索器**：只把已绑定的 premise 放入 evidence 字段，hypothesis 放入 claim 字段；不从全文重新选择能支持主张的句子，不加入外部证据，不以 rationale 重建分母。既有 support 的来源→断言方向、atomic recall 的断言→来源原子方向不交换。类别支持与关系支持分开；fine→coarse 的合法继承、残余路由排除、mask 视图和 named recoverability 诊断均保留。

官方代码审阅发现的前置问题：

1. `predict.py` 固定 `.to(cuda:...)`，`requirements.txt` 固定旧 Torch/Lightning/Transformers；未来须有独立、可验证 CPU/offline 入口，不直接运行旧安装脚本，不修改 Qwen 环境。
2. 数据入口使用 `allenai/longformer-large-4096` tokenizer、附加 tokens、claim-first 串接及 global attention mask。不能套用 RoBERTa 的普通 paired encoding；须固定实际 tokenizer revision、附加 tokens、句界和 attention masks，并核对完整输入身份。
3. 原 checkpoint 是 Lightning `.ckpt`；未知对象和序列化安全性未检查。只接受可证明安全且保持原 state/config 的加载路径；不 unrestricted pickle、不默默转换模型，也不绕过安全加载要求。若必须取额外科学 encoder，先核实必要性、许可和字节清单，不能隐式联网下载。
4. 标签映射固定为代码的 0=`CONTRADICT`、1=`NEI`、2=`SUPPORT`。作为应用映射对应 C/N/E，不能据此宣称两个任务语义完全相同。原代码可带 `label_threshold`；未读取权重，当前不知道其值。为保留本项目 argmax 决策，**必须证明指定 checkpoint 的原生标签规则与三类 argmax 一致**；若不一致，提案停止，不把阈值清空、拟合或改成新的决策规则。禁止 `--no_nei` 和 `--force_rationale`。
5. 官方最终 formatter 省略 NEI，不能用其省略行表示 missing。未来接口应从原 forward/decode 保留每一行三概率、原生标签、rationale 及状态；不把无输出当 neutral。rationale 阈值仅照原配置记录，不成为后设纠错手段。

以上仅是文档化需求，本轮未实现或执行替代模型接口。

## 一次性最小应用检查提案（未授权）

保留原 `configs/evaluation/nli_sanity.synthetic.json` 十例字节及原标签，作为**已知诊断集**；未来只让候选模型执行这些输入，不重跑 RoBERTa。旧模型结果已知，不能把十例称为独立验证集。新建以下六组、每组正反各一次，共 **12 对** synthetic 输入；不是从正式数据提取，也没有观察候选输出。它们在模型选择后固定，独立于原十例文本和候选输出；每组两个方向相关，不能称 12 个统计独立样本。

原十例文件 SHA256：`cad4c3c1bcd910847c793355a213b8fc4b708c8659fcc9d7c7fb0bb4ebcb8580`。未来候选必须另建模型执行身份；不能覆盖该文件里的原 RoBERTa protocol/revision 或复用旧 cache key。

E/C/N 为本项目的方向性预期。每行分别执行 A→B 与 B→A，不平均两个方向。

| 新组别 | A（完整文本） | B（完整文本） | A→B / B→A |
| --- | --- | --- | --- |
| 因果增添 | The study found an association between exposure K and outcome L. | The study found an association between exposure K and outcome L and established that exposure K caused outcome L. | N / E |
| 认识强度 | Compound M may have lowered marker N in this experiment. | Compound M lowered marker N in this experiment. | N / E |
| 条件外推 | Compound Q lowered marker R when stimulus S was present. | Compound Q lowered marker R both when stimulus S was present and when it was absent. | N / E |
| 词汇释义 | Compound J lowered the concentration of marker K. | Compound J decreased marker K concentration. | E / E |
| 类别细化 | Entity V is an enzyme. | Entity V is a kinase, a type of enzyme. | N / E |
| 显式否定 | Under condition H, compound T increased marker U. | Under condition H, compound T did not increase marker U. | C / C |

因果组显式保留 association，避免把“因果总蕴含统计相关”作为未声明公理；条件组不含旧例的 only/always；类别组提供类型关系，避免只测外部本体知识。认识强度组按既有“确定陈述可弱化为可能陈述”的操作解释，预期在运行前冻结，不因输出改写。旧 named/masked 例继续诊断 recoverability；名字所带事实不算显式表达，也不把 masking 写成已验证。

**拟议上限**：一个模型、一次 CPU batch、22 对、batch1、2 CPU、16 GiB、30 分钟、0 GPU；每对完整实际编码及模型内部 padding 后均最多 512 tokens，总输入上限 **11,264 tokens**。这是新提案，不继承已用完的十例审批。编码或内部 padding 超界即停止，不截断或拆成更多请求。无自动重试、无扩大资源、无调参或训练。2×1,800=3,600 allocated CPU-seconds 是预算上限，不是实测消耗或完成保证。获取和环境尚不齐全，实际 tokenizer 长度/加载开销/速度保持未知。

运行前冻结代码、资产、全部文本、预期、映射和解释规则；先完成无神经的精确长度/环境验收，再请求这一个 manifest 的执行许可。**接收规则预先固定**：

- 原十例仍逐例使用原解释；不能通过合并总分掩盖原关键失败。
- 新集合中每个 N/C 案例均不得输出 E；每个 E 案例必须输出 E；显式否定必须 C。任一关键失败或 missing/tie/nonfinite/长度异常，停止候选在受影响测量中的使用；不以其他例子的正确结果抵消。
- 新集合 N→C 是单列的标签分歧，不是 false support，也不能据此报告反驳。保留所有原生三概率，不重编码或重新标注。即便二元支持门槛通过，三类解释仍可不合格。
- named recoverability 与 masked explicit-information 分开：名字诊断不提供显式类别 credit；masked 案例 false E 则停止 masked completeness。保留有效的 finer→coarser 继承判断。
- 通过仅表示这一小组应用检查未发现预定义故障，不证明一般生物医学准确率、不自动授权全量；失败则保留收据，结束本轮替代尝试，**不再搜索/试跑下一个模型**。

## 当前及失败后的受限分析范围

在候选未通过前，或前置条件不能满足/检查失败后，保留既有抽取任务的原生类别/谓词指标、确定性层级映射及显式标签保留分析。可以报告已授权的结构性来源身份、可用性和覆盖状态，不能将结构通过叫语义有效。NLI 支持/原子 recall 的定义和已固定分母身份继续保留，但未测分子记 **unavailable**，不是 0，不计算伪完整性分数。

本复核不生成或重新冻结尚未验收的 atom 分母，不增加人工标注；原定 source-only QC 仍受原上限和验收规则约束。原分层参考样本、π/权重、文档聚类、predicted-positive union 规则和源库存保持原版本。certainty 作者联系草稿保留，许可未明确前不再调查、获取或装包，不发送任何通信。

## 尚需满足的具体条件

1. 明确 `scifact.ckpt` 及必要 tokenizer/encoder 的适用权重使用条款；代码 MIT 不能代替外部权重确认。需要作者澄清时只准备问题，外发须另获指令。
2. 将 S3 `latest` 指针转成可追踪的唯一对象身份：版本/来源记录、精确文件名与字节数、上游校验依据、下载后 SHA256、tokenizer/config/code revisions；先形成严格 allowlist 与总量，再单独请求获取批准。当前字节上限未定，不能沿用旧 NLI 或 certainty 的获取预算。
3. 单独 CPU 环境的精确版本和 wheel 清单、包下载/展开限额及安装批准；证实 `.ckpt` 安全加载、离线资产完整、数值/标签/原生决策一致，不安装旧共享环境，不隐式下载。
4. 22 对的精确编码长度、CPU 资源上限、输出位置、失败规则和有效期全部写入新的私有审批清单，研究者单独批准后才运行一次。任何全量测量都需另外审批。

本轮只完成文献/代码 metadata 审阅和文档准备，没有模型或数据集下载、包安装、神经执行、GPU 作业、阈值拟合或全量评价。

## 公开来源

1. Wadden et al. (2020), *Fact or Fiction: Verifying Scientific Claims*, EMNLP. [论文](https://aclanthology.org/2020.emnlp-main.609/)。
2. Wadden et al. (2022), *MultiVerS: Improving scientific claim verification with weak supervision and full-document context*, Findings NAACL. [论文及 PDF](https://aclanthology.org/2022.findings-naacl.6/)，重点 §3–5、Table 1、§5.2 和 Appendix C.4；跨数据集泛化限制不能省略。
3. MultiVerS 作者仓库，固定审阅 revision `a6ce033f0e17ae38c1f102eae1ee4ca213fbbe2e`：[README](https://github.com/dwadden/multivers/blob/a6ce033f0e17ae38c1f102eae1ee4ca213fbbe2e/README.md)、[MIT](https://github.com/dwadden/multivers/blob/a6ce033f0e17ae38c1f102eae1ee4ca213fbbe2e/LICENSE)、[checkpoint 定位脚本](https://github.com/dwadden/multivers/blob/a6ce033f0e17ae38c1f102eae1ee4ca213fbbe2e/script/get_checkpoint.py)、[模型](https://github.com/dwadden/multivers/blob/a6ce033f0e17ae38c1f102eae1ee4ca213fbbe2e/multivers/model.py)、[输入](https://github.com/dwadden/multivers/blob/a6ce033f0e17ae38c1f102eae1ee4ca213fbbe2e/multivers/data.py)、[预测](https://github.com/dwadden/multivers/blob/a6ce033f0e17ae38c1f102eae1ee4ca213fbbe2e/multivers/predict.py)、[训练版本说明](https://github.com/dwadden/multivers/blob/a6ce033f0e17ae38c1f102eae1ee4ca213fbbe2e/doc/training.md)。
4. Bastan et al. (2022), *BioNLI: Generating a Biomedical NLI Dataset Using Lexico-semantic Constraints for Adversarial Examples*, Findings EMNLP. [论文](https://aclanthology.org/2022.findings-emnlp.374/)，§4.1 二类实现、Table 5 和错误分析；[作者仓库及数据许可](https://github.com/StonyBrookNLP/BioNLI)。
5. Romanov & Shivade (2018), *Lessons from Natural Language Inference in the Clinical Domain*, EMNLP. [论文](https://aclanthology.org/D18-1187/)。
6. Phan et al. (2021), *SciFive: a text-to-text transformer model for biomedical literature*. [原始预印本](https://arxiv.org/abs/2106.03598)，§4.2 规模；[作者代码 MIT](https://github.com/justinphan3110/SciFive/blob/main/LICENSE)。
7. [SciFive MedNLI 模型卡](https://huggingface.co/razent/SciFive-large-Pubmed_PMC-MedNLI/tree/99fffdb01c4d30f6289090ae2d2ce4f5b7bc4970)；仅读取 card/API 元数据，未读取权重。
8. Adams, Zuckerg & Elhadad (2023), *A Meta-Evaluation of Faithfulness Metrics for Long-Form Hospital-Course Summarization*, MLHC/PMLR 219. [论文](https://proceedings.mlr.press/v219/adams23a.html)，§6 对 SciFive 的实际用法及临床场景局限。
9. You & Guo (2026), *PlainQAFact: Retrieval-augmented factual consistency evaluation metric for biomedical plain language summarization*, JBI 178:105019. [DOI](https://doi.org/10.1016/j.jbi.2026.105019)，[作者全文](https://arxiv.org/html/2503.08890v2)，[实现及组件](https://github.com/zhiwenyou103/PlainQAFact)。
10. PlainQAFact [代码 Apache-2.0](https://github.com/zhiwenyou103/PlainQAFact/blob/main/LICENSE)、[QG 模型及 Apache-2.0](https://huggingface.co/uzw/bart-large-question-generation)、[Llama 3.1 许可](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/blob/main/LICENSE)。
11. Patro & Baruah (2021), *A Simple Three-Step Approach for the Automatic Detection of Exaggerated Statements in Health Science News*, EACL. [论文](https://aclanthology.org/2021.eacl-main.289/)，§4 和 §5；代码短链接未能解析，未据此杜撰可获取权重或许可。
