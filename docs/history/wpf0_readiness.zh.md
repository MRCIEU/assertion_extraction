# WP-F0：有界硬件验收与资源复核

该入口只执行研究者批准的 WP-F0 准备测试，不运行正式矩阵。复用三组协议提交 `68be9fe34ca0849a1a2f4ad7bec7a492788eb9cd`。该准备树与既有 WP2A 执行树保持不变，代码位于独立 `review/wpf0-final-readiness` 分支；不合并 main 或平行分支。

唯一资源控制器仍是 ResourceLedger v2.1。WP-F0 总新增 ceiling 为 10,800 GPU秒，含失败、启动和恢复；项目累计21,600，最大并发2，期限2026-12-06T09:28:00Z不变。新增 authority validator 约束精确批准来源、资产/协议/环境/固定样本、资源 profile、完整历史消费和未结预留。保守采用每逻辑工作最多两次 allocation attempt；恢复必须有具体修正和失败终态结算。不得将余额转成正式实验许可。

获取固定 bitsandbytes 0.48.2 wheel 和 BiomedBERT revision e1354b7 权重；总外部响应体 bytes 上限550,000,000。项目隔离依赖目录，不更换 Torch/共享环境。首次模型加载前校验实际CUDA、BF16、内存、依赖来源和全部模型资产。正式执行的硬件acceptance门槛保持不变；唯一新增 readiness capability 在已经取得 canonical running claim 后测试尚未验证的配置，配置中仍保留 hardware_validated=false。

首波采用两个独立RTX3090 allocations：A测试E0/P0、E2/P3、E4/P3、E5/P3中固定开发请求；B测试E0/P0与E5/P3的完整accumulation、selected-position loss、gradient、paged optimizer和fresh-process恢复。各训练条件选择32条冻结train样本，包含原token清单实际最长样本，reference两步后新进程从第一步恢复并仅重演第二步。每条件共48次训练呈现、三次实际更新；学习率日程保留完整正式horizon，测试checkpoint明确非正式完成产物。不改变schema/prompt/目标，不读test/BC8结局。

A每条件至多3次生成，greedy/non-thinking、384 token cap、NF4 double quant、BF16 compute、batch1，不采用WP2A失败的cache/batch优化。B不在training allocation偷跑生成；后续adapter inference及C训练/FP32 forward在相同包内另波绑定。canonical controller不允许第三个未结allocation，因此首波提交后按Submit–Detach–Resume交接，不在聊天保持等待。

完整checkpoint复用原model/adapter、optimizer、scheduler、RNG、cursor和文件hash接口。恢复比较第二步loss、参数、optimizer、scheduler和RNG值，不用仅“成功读取文件”代替正确恢复。timing分别保存加载、optimizer step、hash与checkpoint写盘；显存同时记录allocated/reserved，最终allocation GPU用量以Slurm终态结算。未测到的指标保留未知，C processed window tokens不得当生成速度。

存储审计只读metadata，不展开大archive。历史/科学资产/可能重复的checkpoint均进入一个汇总proposal；未证明既可再生又无引用的临时文件不自动删除。完整正式首波方案须在实际硬件回执后选择完整schema block，明确14–30小时目标能否覆盖训练、dev selection、test/BC8推理、启动与checkpoint；不得减少科学总体以伪造可完成性。
