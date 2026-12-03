# Stage 4S：CUDA 环境与启动器修正

本轮不把加载前 CUDA 环境失败描述为 Qwen 推理能力失败。`torch.__version__` 和 `torch.version.cuda` 只是包标签；运行时还核验实际 `_C` 路径、CUDA 编译支持和显式初始化异常。私有 CPU 调查及历史作业证据保留在 BP1；不修改既有 Conda 环境。

## 提前失败，保留全部原有门槛

原有 approval、reservation、manifest identity、submission intent、job binding 和一次性 runtime claim 不变。claim 后先核验轻量环境和设备，再进行完整 checkpoint SHA、tokenizer、精确任务校验和模型加载。设备门槛失败时仍保存 allowlist 环境、nvidia-smi 和 CUDA 初始化异常。没有移除或缩减 full-checkpoint 校验。

Slurm 允许两种一致表示：typed `AllocTRES`，或 generic `AllocTRES gres/gpu=1` 加精确 typed `TresPerNode`。同时存在时必须一致。实际 CUDA 设备数量、产品名、显存、compute capability 和 BF16 支持仍是模型运行的必要条件；请求的型号不作为实际型号证明。

## 独立的零模型诊断

新增 `cuda_diagnostic` 模式，资源上限固定为一张 RTX3090、4 CPU、32 GiB、120秒，所有模型请求、token和训练计数为0。`cuda_diagnostic.py` 在既有 v2.1 ledger claim 内只启动一个显式 Conda 激活的 hf-hpc probe；controller 也使用 hf-hpc Python。仅做32×32 BF16矩阵运算，运算前检查实际设备和Slurm资源一致。无模型、tokenizer、下载、安装或重试。

`bp1_conda_python.sh` 接受已绑定的Conda初始化文件及环境前缀；不加载未经证据确认的module，不设置CUDA_VISIBLE_DEVICES，不拼接未经确认的LD_LIBRARY_PATH。保留Slurm传入的可见性并关闭user-site。只在激活期间使用libarrow脚本已有的跳过条件，防止可选GDB symlink维护写入环境；不会安装或修改包。正式研究launcher仍需新的环境身份和单独验收，不能直接切换版本。

诊断 controller 最多等待100秒，并受 Slurm 剩余时间减10秒约束；超限记录并终止同一子进程，不产生另一次allocation。120秒Slurm上限保留，预终止信号提前10秒。只有一次allocation，比较失败也不重试。

## 同一本账本，单独授权

本文件的 Stage 4S correction history 已由 Stage 5I 合并。原追加120秒的诊断账本扩展被 v2.1 正式替代，不保留竞争协议；原私有草案保持历史记录，但不能激活。

原科学 smoke 的剩余预算不授权诊断。唯一 canonical ledger 必须先在明确 migration、独立 project cumulative budget、精确 diagnostic phase 和有效期审批下迁移为 v2.1。项目总额不能由 phase ceilings 相加推断。诊断 phase 最多120 GPU-seconds、单一 execution/attempt、零科学计数、禁止重试。snapshot/intent/committed 证据沿用 v2.1 immutable/fsync 流程，原失败117秒、approval、workload、execution 与 accounting 全部保留。准备和测试不修改真实账本。

实际提交继续调用 `stage4_integrated_execution.submit`，保留 reserve → bind manifest → persistent intent → single sbatch → bind job → one-time claim → terminal sacct。原失败job及其科学身份不重写。

## 验收范围

模型无关测试覆盖真实runtime顺序、CPU二进制与CUDA标签冲突、BP1实际资源字段结构、错误型号/显存/能力拒绝、诊断独立许可、零工作量约束及v2.1迁移后历史保留。CPU测试不是GPU功能证明。

私有报告必须区分：推荐优先诊断的候选环境、实际GPU诊断通过的环境、与冻结科学任务完全兼容的最终环境。HF/PEFT/Tokenizer版本变化及缺失依赖未验收时，不宣称原LoRA已可执行。
