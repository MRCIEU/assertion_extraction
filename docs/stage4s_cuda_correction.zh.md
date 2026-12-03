# Stage 4S：CUDA 环境与启动器修正

本轮不把加载前 CUDA 环境失败描述为 Qwen 推理能力失败。`torch.__version__` 和 `torch.version.cuda` 只是包标签；运行时还核验实际 `_C` 路径、CUDA 编译支持和显式初始化异常。私有 CPU 调查及历史作业证据保留在 BP1；不修改既有 Conda 环境。

## 提前失败，保留全部原有门槛

原有 approval、reservation、manifest identity、submission intent、job binding 和一次性 runtime claim 不变。claim 后先核验轻量环境和设备，再进行完整 checkpoint SHA、tokenizer、精确任务校验和模型加载。设备门槛失败时仍保存 allowlist 环境、nvidia-smi 和 CUDA 初始化异常。没有移除或缩减 full-checkpoint 校验。

Slurm 允许两种一致表示：typed `AllocTRES`，或 generic `AllocTRES gres/gpu=1` 加精确 typed `TresPerNode`。同时存在时必须一致。实际 CUDA 设备数量、产品名、显存、compute capability 和 BF16 支持仍是模型运行的必要条件；请求的型号不作为实际型号证明。

## 独立的零模型诊断

新增 `cuda_diagnostic` 模式，资源上限固定为一张 RTX3090、4 CPU、32 GiB、120秒，所有模型请求、token和训练计数为0。`cuda_diagnostic.py` 在既有 ledger claim 内启动最多两个fresh Python：优先现有hf-hpc的显式Conda激活，其后在时间允许时检查旧shared Python。仅做32×32 BF16矩阵运算，运算前检查实际设备和Slurm资源一致。无模型、tokenizer、下载、安装或重试。

`bp1_conda_python.sh` 接受已绑定的Conda初始化文件及环境前缀；不加载未经证据确认的module，不设置CUDA_VISIBLE_DEVICES，不拼接未经确认的LD_LIBRARY_PATH。保留Slurm传入的可见性并关闭user-site。只在激活期间使用libarrow脚本已有的跳过条件，防止可选GDB symlink维护写入环境；不会安装或修改包。正式研究launcher仍需新的环境身份和单独验收，不能直接切换版本。

诊断controller最多等待100秒子进程总时限，hf-hpc最多75秒，shared最多剩余30秒；超限记录并终止同一子进程，不产生另一次allocation。120秒Slurm上限保留，预终止信号提前10秒。只有一次allocation，比较失败也不重试。

## 同一本账本，单独授权

原科学smoke的剩余预算不授权诊断。准备阶段不改canonical ledger。收到明确诊断许可后，`ResourceLedger.append_diagnostic_grant` 才能在已验证POSIX锁内追加恰好120 GPU-seconds的diagnostic-only授权，并保留原entries、失败消耗、receipts及历史approval/workload身份；仅允许在既有分配全部结算后执行。

新的grant仍使用原ledger path和project/budget identity；其唯一work unit是零科学工作量诊断，不能执行旧科学proposal或新建独立ledger。新增累计预算不赋予重复诊断权限，同一unit的重复reservation仍被拒绝。任何后续研究运行都需要再次明确绑定环境、代码和批准范围。

实际提交继续调用 `stage4_integrated_execution.submit`，保留 reserve → bind manifest → persistent intent → single sbatch → bind job → one-time claim → terminal sacct。原失败job及其科学身份不重写。

## 验收范围

模型无关测试覆盖真实runtime顺序、CPU二进制与CUDA标签冲突、BP1实际资源字段结构、错误型号/显存/能力拒绝、诊断独立许可、零工作量约束及账本追加授权后历史保留。CPU测试不是GPU功能证明。

私有报告必须区分：推荐优先诊断的候选环境、实际GPU诊断通过的环境、与冻结科学任务完全兼容的最终环境。HF/PEFT/Tokenizer版本变化及缺失依赖未验收时，不宣称原LoRA已可执行。
