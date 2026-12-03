# Stage 4D：统一资源规划、预留和记账接口

本分支交付 **RESOURCE PLANNING IMPLEMENTATION READY**。它不代表 **FINAL EXECUTION BUDGET APPROVED**，也不授权提交作业。所有示例均为 synthetic；模板的 `state` 为 `draft`，总批准预算为零。模块不导入模型、tokenizer、Torch，也没有调用 `sbatch`、`srun`、`scancel` 或历史控制器的执行路径。

## 所有权和复用边界

- Stage 4A 决定科学矩阵、最终数据总体、切分、层级、训练抽样顺序和有效输出判定。D 不沿用历史候选数，不修改条件以节省预算。
- Stage 4B 提供固定 checkpoint、adapter、tokenizer、chat template、环境的内容身份，以及最终输入的实际 token 计数。
- Stage 4C 提供经核验的集群资源 profile、禁用的 `bp1-execution/v1` 配置和未来获批作业内的环境/分配检查；D 提供唯一项目级预算账本。
- 实际 profile、审批、账本、统计、候选/概念标识和内部路径只放在 BP1 外置私有目录。通用代码、契约、合成例子和测试可以进入 Git。

已审阅 `qwen_workload`、`execution_plan`、`production_plan`、`production_dispatch`、`production_runtime`、`production_inference`、`generation_ledger`、`batch_plan` 和 `formal_launch`。复用 `batch_plan.prompt_sha256` 作为规范 JSON 内容指纹的底层函数；保持原有模型加载、推理和训练实现的所有权，不复制后端或训练循环。

旧 `qwen_workload` 包含 few-shot、历史数据目录和固定旧矩阵，不适合作为新任务计数器。旧 `production_runtime.controller_transaction` 的思路是整段事务加锁，但排他创建文件的锁在进程崩溃后可能残留；旧读取函数将缺失状态当空字典。新账本用持久锁文件上的 `flock`、原子替换和 fsync，缺失账本直接阻断。旧 `production_plan` 的 Isambard 账户、并发/队列上限、自动重试策略、`formal_launch` 自动续排均不接入。旧批次恢复会重跑部分完成的整批；新计划只接收完整身份绑定的 accepted receipt，不自动重试失败/不确定请求。历史文件保持不变。

## 审批契约 `resource-approval-v1`

入口：`resource_contract.validate_approval` / `validate_proposal` / `bind_workload`。字段如下：

| 字段 | 含义 |
|---|---|
| `approval_id`, `project_id`, `budget_id` | 审批身份、项目身份、唯一共享预算身份；训练和推理不能分别建独立预算 |
| `state`, `authority`, `statement`, `validity_scope` | 默认 draft；真实审批由研究者明确授权后建立受控私有文件；程序不会把计划改成批准 |
| `valid_from`, `valid_until` | 带时区的生效/到期时间；预留及提交意图检查时间窗；排队至过期后运行也必须停止 |
| `identities` | 精确运行身份列表：40 位 repository commit、model/adapter/tokenizer/environment/dataset/schema/prompt/decoding 内容身份、backend、seed |
| `conditions` | 精确 `dataset/split/entity/predicate/setting` 列表；setting 仅 zero_shot、sft_eval、sft_train |
| `matrix_sha256` | 完整冻结 workload 的规范 JSON 指纹，不是候选数或条件数 |
| `limits` | 全审批累计 requests、input_tokens、output_tokens、training_steps、training_examples、target_tokens；单项 max_input_tokens_per_request、max_output_tokens_per_request、max_sequence_tokens |
| `max_gpus`, `max_concurrency` | 初始均为 1；多 GPU 仅允许做估算，不能形成可执行 wave |
| `max_walltime_seconds` | 单次分配上限；分波时向上取整至整分钟，并计入预算 |
| `total_gpu_seconds` | 项目总批准 GPU allocation-seconds；展示 GPU-hours 时除以 3600，内部避免浮点预算比较 |
| `scheduler` | cluster、account、partition、profile_sha256，必须匹配 C 的私有核验 profile |
| `ledger_path`, `output_root` | 所有会话共享唯一绝对账本路径；输出必须位于批准目录之内 |
| `automatic_retry`, `automatic_requeue` | 均必须 false |

model/adapter 等身份应是 B/A 提供的不可变内容指纹或包含精确 revision/checksum 的规范对象，不能只填显示名称。`adapter="none"` 只表示未使用 adapter。C 在运行前核对实际文件和环境。对新训练得到、尚未存在的 adapter，只能先规划；真实评估需将最终 adapter 身份纳入明确批准的修订。模板或文件中的 true 本身不是研究者授权证据；运行目录访问权限和跨阶段集成必须保证审批来源可信。本工具不是对恶意篡改账本的安全隔离系统。

`proposal` 绑定 work unit IDs、完整身份、条件、输出目录、依赖、资源上限和各项计数，`execution_id` 是除自身字段外全部内容的 SHA-256。预留时根据冻结 workload 重新计算计数和条件，拒绝伪造的较小工作量。所有已尝试的工作量按其上限累计；失败后不自动退还 request/step 配额。GPU 费用按实际分配结算。只有提交前安全撤销的预留可以退还其工作量上限。

## 一个共享账本和提交失败窗口

`ResourceLedger(path, approval, profile, workload)` 要求 profile 指向同一个账本路径，内容指纹匹配，调度/token 查询和共享文件系统锁已核验。`initialize()` 必须显式调用；已有文件不得初始化覆盖。当前阶段没有建立实际批准账本。

每次预留都在文件锁内刷新/核对 scheduler snapshot，然后执行：

```
已结算的实际 GPU-seconds + 所有未结算预留的最大 GPU-seconds
    + 本次 proposed_gpus × proposed_walltime_seconds
    <= 项目总批准 GPU-seconds
```

reserved、submitting、pending、running、accounting_wait 均占完整预算和一个并发槽。snapshot 必须完整、30 秒内取得，记账时间范围覆盖账本建立时间。所有当前用户未登记的 GPU 作业也会阻断新预留，避免其他会话绕开统一并发限制。CPU 作业不占 GPU 槽。无法理解的数组/异构作业/调度状态直接阻断。

未来一次获批的提交过程：

1. C 取得当前 scheduler snapshot；D `reserve()` 原子预留预算。
2. C 构造最终执行 manifest；其中 `reservation_id` 使用 D 返回的唯一 token，`resource_identity` 使用 proposal 的完整身份。D `bind_execution_manifest()` 检查 C 的上限与 proposal 一致并绑定文件字节 SHA-256。这样避免 manifest 与 reservation 互相包含 hash 的循环。
3. `begin_submission()` 先持久化 submitting 状态，并只返回一次提交意图。未来提交桥必须把 token 原样放入 Slurm `--comment`，设置 no-requeue，且只调用一次 scheduler。**本分支没有该提交桥，不会提交作业。**
4. 返回确定 job ID 后调用 `bind_job()`。若崩溃、超时、输出丢失或 scheduler 返回不明确，不得再提交；保持 submitting 和全额预算。
5. `reconcile()` 在 queue/accounting 中按唯一 token 恢复 job ID。无匹配记录仍然不能证明没提交；保留预留并阻断。多个 job ID 使用同一 token 时冻结账本，不能任选一个或忽略重复费用。

Slurm 提交不是具备原子幂等性的远端事务，因此无法自动保证跨系统“恰好一次”。此设计使用持久 intent 和不确定即停止来防止重复。即使程序在 intent 写入后、真正调用 scheduler 前崩溃，也保守冻结，需单独人工核验与明确修订。`release_unsubmitted()` 只接受从未进入 submitting 的 reserved 状态。禁止因进程退出、异常或 squeue 暂时查不到作业而释放预留。

`claim_existing_reservation()` 是 C 运行入口的 context manager：必须匹配已经登记且 RUNNING 的 job ID、manifest hash，并且只能领取一次；退出或抛异常不会释放预算。`resource_bridge.ResourceRuntimeBinding` 提供 C 所需的同名接口。C 仍负责实际 GPU/GRES/QOS/显存/离线文件和运行计数检查；不允许绕过这些检查直接调用模型。

## Slurm 实际分配记账

`SlurmAccounting` 仅调用当前用户的 `sacct` 和 `squeue`。用 allocation 级记录，排除 `.batch/.extern` 等 step，避免重复计算。保存 JobID、Cluster、Account、Partition、State、Submit、Start、End、ElapsedRaw、ReqTRES、AllocTRES、Comment、Restarts。日期按 UTC 查询；必要字段不支持、查询错误、警告或截断结果都不能当成空记录。

分配费用为 `ElapsedRaw × AllocTRES 的 GPU 数`，不使用 Python 运行时间、GPU 利用率或 Isambard node-hours。同时存在 `gres/gpu` 和 `gres/gpu:<type>` 时不能相加；若数量矛盾则阻断。单独保留 billing TRES 和对应 TRES-seconds，不把它们称为 GPU-hours、货币价格或特定 BP1 fair-share 权重。[Slurm sacct 官方字段说明](https://slurm.schedmd.com/sacct.html)说明了 allocation、ElapsedRaw、AllocTRES、Comment、Restarts 及 billing 的含义。

FAILED/CANCELLED/TIMEOUT/OOM 等已经分配 GPU 的作业正常累计实际费用。排队取消只有在 terminal accounting 明确显示未开始、elapsed=0、无 GPU 分配时才结算为零。终止记录还需至少 60 秒稳定窗口且不在 queue 中；这只是保守等待，不是假定 Slurm 的最终一致性保证。记录缺失、缺少 AllocTRES、发生重排或不明状态时保留全额预留。后续账目修正/资源数改变/实际超出预留时保存实际费用并冻结新预留，不把费用截断到预算内。

`record_accepted()` 与资源结算分开。A/C 可以为已结算的失败作业保留完整有效的原子 work unit receipt；receipt 必须绑定 unit hash 和 artifact hash，不能替换既有 accepted 输出。依赖只有在相应 receipt 存在后才释放。失败/不确定 work unit 不会自动重跑；批准扩充、重试或账本迁移需要明确的新审批并保留原账本费用，当前没有自动 migration/reset 命令。

## A/B 输入与工作量估算

`combine_manifests(task, tokens)` 输入两个版本化 JSON：

- A `resource-task-v1`：frozen=true；完整 conditions；identity_scope（tokenizer/prompt/entity_schema/predicate_schema）；units 列表。每个 unit 含 unit_id、kind（inference/training）、完整 identity、depends_on、training_steps、items。每个 item 只有不透明 item_id 和 condition。每次训练 presentation 独立一行，即使输入重复；训练 unit 由 A 在可恢复的 optimiser/checkpoint 边界划定。
- B `resource-tokens-v1`：measured=true；task_sha256 与同一 identity_scope；逐 item 的实际 input_tokens、target_tokens、schema_prefix_tokens、输入 token 序列 SHA-256、schema prefix token 序列 SHA-256。另有 output_tokens_max 和 output_tokens_expected；后者是规划假设或已有测量推导，绝不是尚未生成的实际 token 数。

input_tokens 是最终 chat template 后的输入 token 数，不含 assistant target；训练的 input+target 才是处理量。SFT presentations 已包含重复 epoch/抽样曝光，D 不再次乘以 E×P 或 epoch。计数缺失、额外 item、身份不一致、遗漏条件或依赖环均报错。原文不需要传给 D，tokenizer 加载仍属 B。目录下的 `synthetic_example.json` 展示完整可运行接口，所有数字都是合成示例，不代表 BioRED 或 BC8。

`summarize_workload()` 返回 E×P 数、zero-shot/SFT eval 请求、混合训练 presentations/steps、输入/目标/预计生成 token、按 dataset/split/setting/E/P 的计数、schema prefix 重复和完整输入重复数。相同 token 序列在不同 adapter/model/decoding 身份下不是可复用工作；重复输入仅报告，不自动删除科学请求。

`estimate_wave()` 对不同 GPU/backend/batch_size 接受独立吞吐场景：load_seconds、prefill_tokens_per_second、decode_tokens_per_second、training_tokens_per_second、uncertainty_fraction、contingency_fraction、failed_allocation_seconds。速率是整个 allocation 的吞吐，不是自动按 GPU 数相乘的单卡速率。更大 batch 不自动推定更快；多 GPU 没有默认线性加速。推理使用 prefill 与 decode 分项；训练使用 input+target。训练开发集推理也必须由 A 作为独立 inference unit 明确列出，不能隐藏在训练 token 估计内。

只有 evidence_kind=measured、有效测量引用、匹配的 measured_identity_sha256 和 measured_max_sequence_tokens 才能使用实测场景；其他全部标为 hypothetical。实测率的有效范围还需 C 审阅 GPU 型号、batch、序列长度分布和后端行为。prefix 缓存折扣必须有单独 measured evidence，且 prefill_rate_excludes_cache=true，防止把缓存收益算两次。每个 wave 的缓存从零开始；没有跨作业热缓存假设。

nominal 估计使用 expected output；规划上限使用 output cap 加载/计算时间加 uncertainty、contingency 和 failed allocation 时间，再向上取整到整分钟预留。这些仍是估计；唯一硬预算是实际预留 walltime×GPU 数。失败费用也在实际账本记入；不能用预留 contingency 抵消已经发生的使用。

## 完整矩阵分波

`plan_waves()` 按依赖顺序，将相同完整运行身份、相同 training/inference 类型的 work units 尽量放入同一分配，使一个 wave 只加载一次对应模型/adapter。训练 chunk 保持 A 规定的原子边界。单个 unit 超上限直接报错；完整矩阵超总预算仍返回全部 waves，并标明 full_matrix_exceeds_budget_explicit_revision_required。不会丢条件或静默缩减数据。

所有 wave 都有 requests/steps/examples/token/walltime 的明确上限；无数组、自动提交控制器、自动重试、自动 requeue。accepted receipt 只排除相同完整身份的已验收 unit；部分有效输出留在原位置。单 GPU 与多 GPU 可以独立估算比较，实际 planner 和 approval 仍限制一张 GPU、一个项目并发。

## 使用与最终集成

```
PYTHONPATH=src python3 -m unittest discover -s tests -p test_resource_accounting.py -v
PYTHONPATH=src python3 -m schema_study.resource_plan \
  configs/resources/synthetic_example.json /absolute/external/synthetic-plan.json
```

CLI 只写新的外置规划文件，不覆盖已有结果，不创建批准账本，不提交作业。真实 bundle 和输出应留 BP1；Mac 上只运行合成例子。

与 C 的适配：`resource_bridge.stage4c_fields()` 生成禁用的字段覆盖层；C 的私有模板继续提供 CPU/memory/QOS/typed GRES/interpreter/manifest refs/micro_batch。C 的 `integrate(plan, refs)` 将 `ResourceRuntimeBinding.claim_existing_reservation` 与 A 的 prepare_task、B 的 validate_assets 组合。它不能用计划配置新建第二份预算。执行 manifest 的完整身份和 byte hash 必须先通过 `bind_execution_manifest`，然后才能形成提交 intent。最终提交桥仍待跨阶段集成，当前没有可执行提交命令。

真实启用前仍需：A 最终冻结矩阵和训练 schedule；B 实际 token 与资产/环境身份；C 完整 profile、跨节点共享文件锁证据、GPU 数/实际分配 accounting 回路与吞吐/加载/显存测量；统一批准总额、有效期和每波限制；账户/QOS/父级策略的缺失信息不得推断为无限资源。真实验证不得以此开发任务自动取得 GPU 权限。

锁的承诺有边界：标准 `flock` 只能在实际文件系统正确支持跨节点锁时提供跨节点排他。本地多进程测试证明算法，不证明 BP1 文件系统语义；`ledger_locking_verified=false` 的 profile 不能开启账本。所有会话必须通过唯一账本入口；代码无法阻止用户在外部直接运行 scheduler 命令。
