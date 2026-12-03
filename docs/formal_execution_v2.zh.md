# 正式三组实验的 BP1 执行准备

本模块只增加科学条件状态视图和正式执行入口。准备不授权执行，不建立第二本资源账本，不提交作业，也不修改当前资源额度或历史记录。

`formal_governance_v2.ConditionJournal` 记录矩阵条件状态、证据与 canonical allocation 引用。科学条件和 scheduler allocation 分离：一项 allocation 可顺序处理多个独立条件，且所有预算、并发、尝试次数、预留、提交意图、会计结算仍由现有 `ResourceLedger` 处理。状态视图中的 READY 不能绕过执行入口的逐项验证。

唯一资源账本是 `/user/work/nd23942/project_1_revision/preparation/stage4r_20261203/resource_control/project-ledger.PRIVATE.json`。`resource_snapshot` 只调用该账本的只读 summary。平台成本沿用 `Slurm ElapsedRaw × allocated gres/gpu`，generic 和 typed TRES 不叠加；MIG 实例时间不被自动折算为完整 GPU 时间。物理 GPU 等效时间只有在获得平台转换依据后才填写。

`estimate_cost` 接收真实完成的测量回执和精确工作量。回执必须绑定组别、环境、执行配置、job ID 与证据哈希，区分训练 optimizer step 与推理 prefill/decode token 速率，计入每个独立模型初始化及显式发布余量。缺少测量时返回 null 和 PENDING_HARDWARE_VALIDATION，不产生假值，不跨模型或精度套用速度。`measurement_template` 为现有 profiling 结果提供固定输入合同，不启动新测试。

BiomedBERT 推理使用包含全部重叠窗口的 processed input tokens 和实测 encoder tokens/s，不虚构生成解码速度。训练 step 估算明确不包含尚未单独测量的 development selection 和 checkpoint I/O；不得将这个部分估算标为完整训练成本。

`expected_workload(matrix, dataset, token_statistics, configurations)` 从实际候选计数和已验收 tokenizer 统计生成硬件无关工作量。每个独立训练条件按 `ceil(train_examples / effective_batch) × epochs` 计算 optimizer steps，最后一个不足 batch 的组保留真实样本数。C 的每轮 development selection 全部计入独立 forward examples/tokens；所有组的 BioRED test 与 BC8 两个正式评价总体完整计数，另列矩阵要求的 development 报告评价，不混入两个正式测试数。没有 generation cap 时 output-token 上界保持 null。该输出可用于之后 canonical 资源工作单元的绑定，不注册或预留任何资源。

正式启动清单继承 `bp1-execution/v1` 的 canonical manifest 绑定，并增加 `formal_contract=formal-governance-v2`。必须拥有明确的新正式实验 phase，`production_purpose=formal`、`workload_scope=formal_three_groups`，精确绑定协议、矩阵、数据、环境、condition/config hashes 和各次执行条件。历史 profiling/smoke 批准不可复用为正式训练批准。

文件合同：`formal_refs` 每项为绝对 `path`、实际文件字节 `sha256`，矩阵另外标注 `encoding=jsonl`；`formal_protocol.lock.json` 的内部 `sha256` 必须等于 canonical protocol identity。`formal_binding.protocol_sha256` 使用内部协议身份，matrix/dataset/environment 使用对应引用的实际文件字节 hash。每个 `formal_conditions` 项以 condition/mode/split 唯一定位，包含 `condition_ref`、`config_ref`、内容哈希、group、`mode=train|evaluate`、`bundle_ref`、`data_identity`、`paths`、`hardware_ref`、`asset_receipt_ref` 及可选 checkpoint/resume。`bundle_ref` 必须等于已批准的数据清单引用，data identity 使用该文件 hash。

`hardware_ref` 指向真实验收回执，包含 `status=VALIDATED`、`synthetic=false`、group、operation、configuration/environment SHA、evidence SHA 和 job ID。配置中的 `hardware_validated=true` 单独不足以通过。`asset_receipt_ref` 指向 `status=VERIFIED` 的资产清单，记录 model/tokenizer roots、revision 和每个文件的绝对路径/SHA。既有权重只被引用和验证，不复制。运行入口在已经获批 allocation 中核对 SQLite 字节哈希、模型/tokenizer 文件哈希和 schema label 顺序；此处未执行这些 GPU 入口。

`formal_runtime_context` 在尚未加载模型时依次核验：启用状态、全部绑定文件、正式审批有效期、干净且固定的代码 commit、离线环境、canonical 已运行 reservation、Slurm 实际 allocation、hf-hpc 实际二进制身份、实际 CUDA 设备。随后才构造短期 `FormalRuntimeGate` 回调。每个模型加载/训练步/推理请求可再次核验条件配置、批准有效期和 canonical claim。context 退出后回调失效。退出或异常不会释放预算；只有原会计流程结算实际 allocation 消耗。

`scripts/slurm/bp1_formal_v2.sbatch` 默认不能用准备清单执行。账户、分区、QOS、typed GPU/MIG GRES、CPU、内存和时间均来自精确 verified BP1 profile，不包含 Isambard 参数。`submission_argv` 仅生成带 `--test-only` 的命令，库本身不执行它。未来实际提交仍须使用 canonical ledger 的 reserve → bind_execution_manifest → begin_submission → 单次 scheduler 提交 → bind_job 流程。若返回值不确定，保持 outstanding liability，不重试或推断“未耗用资源”。

科学状态视图通过永久 POSIX lockf 旁文件、fsync 和 atomic replace 写入。相同证据的同状态转移幂等，改变证据或非法倒退拒绝。VALIDATED 要求完整总体与身份核验的产物哈希。OOM、CUDA、节点或重复基础设施失败不自动重试，必须诊断并为具体新尝试单独授权；已耗用额度不会重置。

本轮只执行合成 CPU 测试和 shell 语法检查。此结果不是真实训练、显存、吞吐或正式提交的验收。硬件实测参数、正式 phase 批准和已预留 allocation 是之后启动所需的明确依赖。
