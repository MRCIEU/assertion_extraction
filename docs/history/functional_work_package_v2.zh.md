# Stage 5I：功能 smoke 工作包 v2（待批准）

本次只绑定已验收 hf-hpc 科学身份 b73b0c416d38fbca15abb7e5c24aa55df594515d294fb36642706fa91c6b1e87，不重复诊断或科学准备。显式 Conda launcher 后，调用已验证且 SHA 绑定的 PEFT-only import hook；仅暴露 PEFT，不添加共享 site-packages。实际 Python、包导入路径/版本/文件、Torch C binary 与已记录扩展均核验；CUDA 早期门槛后核验大型 Torch 库及完整 checkpoint。重复 dist-info 不作为实际导入身份依据。没有下载、安装或修改环境。

固定8请求、16样本×2、32 presentations和2步不变；仅更新代码/环境/Tokenizer版本元数据绑定及操作身份。原token IDs、messages、schema、presentation顺序直接复用。推理固定非思考greedy、batch1、uncached。LoRA单次attach、selected-position assistant loss、SMOKE_ONLY checkpoint及观测保留。

新工作包把原推理→LoRA工程依赖移除：两个任务独立读取冻结输入与base checkpoint，独立进程、输出目录及审批phase。不会把推理输出作为训练输入。统一验收仍要求两者实际功能证据和终态账目；任何失败停止后续新分配，保留另一个已经获批运行的任务及有效部分输出，不自动重试。

## 项目修订与并发

真实项目仍为3900 GPU-seconds、并发1、累计166秒。拟议修订为7200秒、并发2；修改必须显式批准。v2.1原migration/project grant不编辑，追加版本化project amendment及只读证据，绑定前一project和精确账本SHA；原历史消费保持。effective project只决定当前累计上限/并发，phase局部上限继续生效。POSIX lockf内原子预留，实际支出+全部最大预留不得超过项目额。支持配置1–4并发不代表授权4；本包仅拟议2，LoRA仍单GPU。

推理phase1200秒，两个互斥proposal（A100或RTX3090），只允许选择一个；LoRA phase2700秒、A100实际显存>=39000MiB。两个最大预留合计3900秒，加历史166为4066秒；7200提案可容纳并发。旧3900额度无法同时预留，禁止绕过。

推理显式 retry_of 指向原加载前失败尝试。环境修复导致code/environment/tokenizer metadata身份变化时，frozen-input retry仍要求全部科学身份、精确token items、conditions和计数一致，且旧尝试终态失败、无已接受输出。新output和attempt不能覆盖旧记录。

## A100优先调度

guarded submission前读取当前scheduler证据，默认合理窗口15分钟。A100预计在窗口内开始则优先；否则仅在RTX3090有更早有界完成估计时选择RTX3090。未知估计不能当成实测速率。最多调用一次推理submit；不改变已排队/已分配GPU，不双投机提交。LoRA不回退RTX3090。

BP1当前公开typed GRES为gpu:a100和gpu:rtx_3090；节点features没有明确full-memory/MIG区分。不能宣称GRES本身保证显存。A100方案实际GPU容量门槛>=39000MiB，RTX3090>=23000MiB，初始化时逐项核验设备名、数量、capability、BF16；不足则不加载模型并结算失败。没有新GPU探测作业。

工作包记录选型证据、排队/执行时间和两个allocation start/end的真实交叠；提交并发不等于执行重叠。回退只在实际证据需要时使用，不另开GPU演示任务。

针对性CPU回归72项通过，实际隔离import绑定通过，未CUDA初始化/模型加载。当前只生成一个禁用工作包及项目/phase审批草案；需研究者明确范围、7200累计额、并发2、兼容GPU profiles、精确proposal identities、有效期及科学测试项目资源许可后才可执行。
