# Stage 4R：资源锁修复与审批准备

本修复从 `2be9bca3fced58a393ccec5605ce8b1915580cfb` 出发。科学 schema、候选总体、`joint-inferable/2.0.0`、训练日程与既有实测 token 产物不重建。推荐训练日程以外部冻结清单的原始内容身份引用，执行仍需单独批准。

## 唯一账本协议

所有资源状态变更继续经过 `ResourceLedger`，底层统一为 `posix-lockf-v1`。采用永久 sidecar inode 上的整文件 POSIX record lock；不回退到 `flock`，不以共享 JSON 标志代替锁。不删除锁文件，不在原地覆盖账本；临时文件 fsync、原子 replace 和父目录 fsync 保持不变。

POSIX 锁由进程持有，因此同一进程的多个线程额外共用互斥锁；线程锁只解决进程内互斥。嵌套事务拒绝，fork 子进程重建本地锁注册表，跨进程/节点依靠 record lock。获取超时、系统不支持、锁 inode 被替换或锁路径为 symlink 均停止该事务。

账本升级为 `resource-ledger-v2`，保存 `locking_protocol`。旧程序拒绝新账本，新程序拒绝旧账本；不存在自动迁移、清零或混用锁协议。历史 synthetic 账本保留。未来项目账本只有一个 canonical path。

profile 必须绑定 `ledger_locking.protocol`、精确目录、实际双节点验证证据 SHA，并明确 `ledger_locking_verified`。仅通过同节点测试不能置真。验证应包含互斥、释放、进程终止、并发预留、持久更新、重复 claim 和崩溃重开；具体机器证据只保存在外部存储。挂载或系统锁配置改变后应重新验证；文件系统名称本身不是证据。

经验证的共享文件系统可直接使用这一唯一事务接口，无需常驻控制服务。worker 的一次性 claim 也必须经过同一锁和账本，不能自行修改 JSON。claim 在 yield 前持久化，丢失响应或进程死亡不会清除它；不能自动领取第二次。manifest 的期限保存在账本中，claim 与最终模型加载前均检查有效期。提交不确定时保留 intent、预算和唯一 scheduler comment，显式 reconciliation 恢复，禁止重试提交。

两个 smoke 可以共享一个 profile 中的 `resources_by_mode`：每个 mode 都必须匹配完整的精确资源字典。它们共享 workload、approval、ledger、并发上限与总预算，不以两本账规避总额。缺失 mode 或同时提供歧义的 `resources` 均拒绝。实际批准仍需完整身份、有效期和预算。

## 长序列 smoke 的内存路径

离线 Qwen loader 显式选择 Transformers SDPA；不安装额外框架，不改变 BF16 或模型 revision。实际 CUDA kernel、显存峰值和容量仍须由另行批准的 smoke 测量。

LoRA smoke 使用 `assistant_position_loss`：完整序列仍经过 transformer，只在被监督目标的前一位置生成词表 logits，再按原有 ignore-index 与 mean reduction 计算 FP32 causal cross entropy。提示词和 padding 不参与损失，EOS 与既有 assistant suffix 保持原监督范围。不把最后一个 token 当作第一个目标，不把标签重复右移。

冻结环境的 Qwen3 forward 支持 tensor `logits_to_keep`。测试仅使用 synthetic logits 数组，比较 dense causal CE 与选择后 CE 的数值及 logits 梯度（含不同边界和 padding）；没有构造、加载或训练神经模型。实际 LoRA smoke 仍需核验有限损失、梯度、checkpoint、峰值显存和 GPU accounting。通用历史 `fit` 默认损失不变，只有明确提供该 loss callable 的新 smoke 使用此优化。

## 后续效率剖析提案（未授权）

功能 smoke 通过后，单独提出一个有界的小型 profiling 分配，复用同一批输入、精确 token IDs、seed、greedy decoding 与输出上限。先分别记录冷模型加载、冷 prefill、同 schema 的重复 prefill、decode、端到端耗时和峰值显存；再在同一输入顺序下比较 batch 1 和可容纳的 batch 2，不自动递增显存或 GPU 数量。

当前 Transformers 路径支持左 padding 批量生成，尚无跨请求 prefix-cache 实现。可行性检查应比较完整 token 前缀的逐 token 一致性；模板文本相同不保证切分边界相同。KV 缓存须绑定 checkpoint、adapter、精度、位置、mask 与精确 prefix tokens，分支请求不能原地复用会变更的 cache 对象。先做未缓存/缓存输出与 token 对应验证，再测重复 prefill；仅 GPU 热机或重复运行更快不能称为 prefix-cache 收益。禁止假设线性多 GPU 加速。

## 历史回归

Stage 4I 所报 12 failures 与 1 collection error，在集成前 Stage 4A 基线的同一精确测试上复现。9 项为历史机器路径/产物依赖（含 collection error）；4 项为过时的矩阵数量、旧输出文件名和缺失上下文验收前置条件的测试预期。历史测试及科学预期未改写，没有缺失测试依赖被伪装成通过。完整历史套件未宣称全绿。逐项比较和日志留在外部报告。

## 运行边界与政策

全部实际验证仅使用短时 CPU 合成作业；GPU smoke manifests 始终禁用。没有提交 GPU、加载模型、运行推理或训练。真实 GPU TRES/失败计费验证留给首次明确批准的 GPU smoke。

[Bristol HPC usage policy](https://www.bristol.ac.uk/acrc/high-performance-computing/hpc-systems-policy/hpc-usage-policy/) 要求计算作业经调度器在 compute nodes 执行；login nodes 用于代码、文件操作和提交。无需引入 login-node 常驻服务。[系统政策](https://www.bristol.ac.uk/acrc/high-performance-computing/hpc-systems-policy/)说明 HPC 存储不保证备份；持久化事务不等于灾难备份。原始恢复与审计证据按项目现有存储安排保留。
