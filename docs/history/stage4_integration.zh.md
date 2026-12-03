# Stage 4I：集成准备与关闭的执行边界

本分支以 Stage 4A 的完整历史为基线，合并 B、C、D、E 的完整历史。原分支和 main 不变。准备代码、真实数据核验和 GPU 实测是三个独立状态；此文档不是执行许可。

## 来源与冲突处理

| 阶段 | 接受提交 | 保留职责 |
| --- | --- | --- |
| A | f397f134aaaae22e3ed543af829cba4320972828 | 冻结 schema、总体、任务、严格 parser |
| B | f0e6d97bf8d8e9b43a52d43137395017d0d3046d | 固定离线 checkpoint、tokenizer、assistant 边界 |
| C | 1f5095eab65061b8a39d616e6dfc5d2cd2d32c4a | 分配核验、单 GPU 有界后端、禁用模板 |
| D | 4aa613b893ccfe0ef81ff59de33a26238bd1ac84 | 唯一账本、资源预留、提交意图、Slurm 结算 |
| E | 3cbba89c63388750939e8004f8f01add690158bb | 来源对应、语义评价、确定性与支持/完整性协议 |

B、C 自动合并。D、E 仅在 `docs/README.md` 索引追加处冲突；三个新增接口入口全部保留，没有选择性丢弃实现。历史实验约定保留作历史记录，不能用于授权新的矩阵。

## 科学边界

保留 E0–E5、P0–P3、Qwen3-8B、seed 13、zero-shot 与一个共享 schema-conditioned adapter。训练只能读取 BioRED train。CellLine 和 OrganismTaxon 没有 principal candidate-argument 训练曝光；不能把六个原生类别写成六类经验覆盖。

`integrated_acceptance` 提供原生类型、全部类别、gold non-residual 子总体和 residual 预测报告。无效/缺失输出仍计入分母。残余类表示映射或可判别信息不足，不表示生物学阴性。训练比较保留原始 one-presentation manifest，另行生成二次、三次和固定预算分层方案；最终训练日程仍须审批。凑足 effective batch 16 的尾部重复必须显式计数。

## 显式 prompt 版本

原 `joint-canonical/1.1.0` 不变。`integrated_prompt` 新增 `joint-inferable/2.0.0`，明确模型只能依据定义、目标名称、源文本和已有生物医学知识分类；不可调用未提供的冻结资源分配。schema、类别身份、定义、父映射及 gold 映射均不变。

操作性 residual 的 gold 可能由资源缺失决定，而该缺失对模型不可见。新提示消除了不可能执行的查询指令，不能消除这一可识别性限制。不能把此类错误全部解释为生物医学类型辨识失败。新旧 prompt 的性能和缓存不得混用；每条新 reference 必须绑定新的 prompt hash。

## 执行接口

`stage4_integrated_execution.integrate(plan, refs)` 组合 A/B/C/D。初始化不导入模型。依次要求：已批准资源合同与完整身份、原子领取既有 reservation、离线资产/环境核验、真实分配核验、精确 token/assistant 边界与有界工作量核验，最后才能调用 B 的离线模型加载器。直接跳过任何状态均失败关闭。

安全禁用示例见 `configs/execution/integrated_task.disabled.json`，所有外部路径和 hash 都是不可执行的占位符。

`integrated-task-v1` 必须提供 accepted、population_id、prompt_version、conditions，以及 schema、rows、resource_profile、resource_workload、resource_proposal 的绝对路径和 SHA-256。训练还必须提供精确 presentation_request_ids。输入清单、profile、账本和结果都置于获批外部存储。环境 manifest 必须绑定 versions 与 scheduler_executables（含 Git）；plan 还须绑定 git_executable。clean shell 不依赖登录 shell 的 PATH。

未来 `submit` 仅按一个事务执行：验证审批 → reserve → 绑定磁盘 manifest → 持久 submission intent → 一次 sbatch（唯一 comment）→ job ID 绑定。超时、错误或不明确响应保留 reservation，必须通过 queue/sacct 恢复，不重试、不重排、不升级分配。terminal reconciliation 是显式操作。准备阶段不调用 GPU 提交函数。

当前后端只实现初始 zero-shot 和新 LoRA smoke。已有 adapter 的 SFT evaluation 加载仍需独立绑定实际训练后 adapter 身份；不能用尚未生成的 adapter 占位符执行最终评价。

## 资源与调度

Stage 4D 的训练 `input_tokens` 与 `target_tokens` 分开记账；C 的训练总处理 token 上限必须是两者之和。使用集合检查 item 身份，避免大总体的二次复杂度。

新增 synthetic CPU transaction 范围严格限定 synthetic 数据、零 GPU、零 GPU 预算和每次不超过十分钟。只有显式 synthetic capability probe 可在尚未证实 comment/locking 时测试能力；这些字段保持真实的 false，不能传给真实研究事务。CPU 结算要求明确 CPU allocation TRES 和 terminal accounting；缺少 GPU TRES不能被解释成已验证 GPU 记账。

如果跨节点 flock 不能互斥，真实执行继续关闭。建议使用单一受控主机上的持久账本服务；所有 reserve、intent、job binding、runtime claim 和 reconcile 由该服务串行执行，worker 只能通过经过身份核验的请求领取一次。需验证服务崩溃恢复、重复请求、失联、审批/manifest 哈希和 accounting 重放后再开启。不能把线程锁或同节点测试代替跨节点证据。

## 语义评价

`integrated_semantics` 显式连接冻结类别、原生 predicate 成员及 joint prediction 状态。reference 与 prediction 共用 verbalisation，合并谓词保持析取语义；operational residual 不进入生物学 source-support 分母。无效输出与有效空关系保持分开。

Pei/Jurgens sentence certainty、NLI factual precision、atomic recall 保留。Dejl graph 为可选路径。真实 localisation、atomic decomposition、许可和 evaluator 权重依赖单独报告；不得为此自动下载或运行 neural evaluator。

## 验证与私有证据

`test_stage4_integrated.py` 与各阶段 model-free suite 应在同一集成提交运行。全历史 suite 中机器专用路径错误、缺失依赖、跳过的神经 fixture 必须逐项记录，不改写历史路径来制造通过。真实 token 分布、CPU 调度记录、锁证据、训练比较及 disabled smoke manifests 只保留在 BP1。具体集成状态以该次私有报告为准。
