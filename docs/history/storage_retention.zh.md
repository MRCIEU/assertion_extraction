# 正式实验存储与保留接口（待研究者批准）

本扩展只适用于未来新生成的正式实验资产。历史 Isambard 档案、已有 checkpoint、既有执行 checkout 与科学结果不迁移、不改写、不清理。本分支未合并主分支，未授予正式执行、真实清理或归档权限。

## checkpoint 生命周期

`checkpoint_retention.publish` 复用 `ledger_lock` 的 POSIX record lock；永久 sidecar inode 不删除。写入独立 pending 目录，保存模型、optimizer/scheduler/RNG 状态、step/epoch/cursor，生成成员 SHA-256 清单与 COMPLETE，fsync 后原子发布。中断产生的 pending 文件保留为失败证据。发布不自动清理。

所有新格式的恢复和评价读取在同一锁内完成。遗留格式保持原样且不能被本保留协议接管。锁服务异常或引用不完整时拒绝清理；单机合成并发测试不是新的跨节点锁验收。

未完成训练保留 latest、previous 及独立 best-dev，并保护 active execution、pending restoration 和 unresolved acceptance 引用。最新两个恢复点都需独立 fresh-process 恢复回执，覆盖 weights、optimizer、scheduler、RNG、step 和 cursor；文件校验不能代替神经恢复验收。依赖清单及其源回执必须绑定哈希，过期计划不能清理。

`export_final` 将选定模型/adapter 与选择证据发布到 rolling root 之外，不包含 optimizer 状态，不删除源 checkpoint。最终导出需要新的模型读取验收，未通过前仍保护完整源状态。只有训练和选择结束、最终导出独立验收、指标与来源清单保留且没有运行/恢复依赖，才可提出退休剩余恢复状态。最终模型永远不在 rolling cleanup 的遍历域。

每个 epoch 的 BioRED dev 指标追加到 `development_metrics.jsonl`，不再只保留历史最佳值。评价入口接受有批准 manifest、独立 final acceptance 和原训练 completion 绑定的最终导出；最终导出明确不可用于恢复训练。

`retirement_plan` 只产生候选清单。`retire_synthetic` 只允许操作操作系统临时目录中有 synthetic 标记的测试资产；没有启用真实删除的参数。其 intent→原子隔离→退休回执流程记录原始 header、成员哈希、操作身份及 weights_available=false，可恢复中断并阻止重复操作。研究者批准未来生产保留政策后，须独立验收其生产清理执行入口；当前代码不自动删除任何真实文件。

## 预测文件数

`prediction_storage.pack_predictions` 只处理已完整验收的预测快照，每批默认 1000 个记录。原始 JSON 字节写入 shard，独立 offset/length/hash 索引保持每条原始内容；COMPLETE 与所有 shard 校验后才发布。源文件保持原样。评价读取接口支持该格式，解析错误和合法空输出不会被丢弃。

不完整推理保留原始 per-request store 供续跑。完成条件的原始单文件副本仅能在 pack 读回、评价等价性验收和未来清理批准后退休；原始记录本身仍永久保存在 pack。失败槽满时阻止下一波，不静默删除腾空间。

## 容量前置检查

`storage_readiness.scenarios` 区分永久模型、完整恢复状态、临时发布、副本并存、失败输出、预测/语义输出和 20% 余量。所有未实测值标明 provisional；正式结果大小与语义输出倍数不能冒充实测上界。测量接口绑定 condition/model/config/environment/checkpoint manifest 及逻辑/分配字节。

`preflight` 使用个人 quota、usage、in_doubt 和文件数，拒绝以文件系统空闲量替代配额。它接收现有执行规划器汇总的所有并发波次和未结存储负债，不建立独立账本。`require_runtime_storage` 在正式运行前重新读取相同用户/fileset 的实时 GPFS 配额，并校验批准的波次/空间上限、恢复验收和保留策略采用状态。未知配额、容量不足、文件数不足、发布空间未计入或政策未批准均拒绝启动。资源与 GPU 授权仍由原 canonical ResourceLedger 管理。

## 持久保存

BP1 工作存储不视作灾难恢复副本。RDSF 保存已验收最终研究资产；独立可恢复的公共 base models 只保存 revision/hash/获取回执，避免重复全模型归档。历史档案独立保留。

按显式成员清单分批传输至新的 staging 名称。由于 RDSF 不在普通 compute 节点挂载，源清单和 SHA-256 在 CPU 作业中计算；传输在机构允许的数据移动路径完成，再将目标批次读回独立 BP1 verification staging，在 CPU 作业中使用 `storage_preservation.verify_readback` 检查成员集合与每项哈希。验证通过后才签收并发布该批次。传输成功退出码不等于内容验收或机构备份成功。本工作包不执行上述真实传输。

政策来源：
- https://www.bristol.ac.uk/acrc/research-data-storage-facility/
- https://www.bristol.ac.uk/acrc/research-data-storage-facility/before-you-apply-for-the-rdsf/
- https://www.bristol.ac.uk/acrc/high-performance-computing/hpc-systems-policy/hpc-usage-policy/
- https://mrcieu.github.io/wiki/articles/using-hpc/
