# WP2A 计算后验收与成本估计

只读取已存在的输出，不加载神经模型或生成新预测。实际解码由既有 tokenizer 对保存 token IDs 复核，严格 parser 重新解析；请求顺序、输入 token SHA、实际执行身份、EOS、输出长度和完整对应关系都必须通过。所有 private 数据与逐请求差异留在 BP1。

`wp2a_acceptance.normalized_result` 将 profiling 记录转换为既有 `production_acceptance.compare_pairs` 合同。直接加载的六请求比较使用 `direct_loader_b1` 比较标识；这不新增执行 backend，也不绕过正式生产入口的模式许可。相同无效标签输出仍然是完整计算观察；两个 null prediction 不算已证实的语义一致。batch/cache 任一请求严格不等价，即不得作为该条件的正式生产优化通过。

计算观察验收、优化模式验收、正式科学执行批准是三种不同状态。完整 profiling unit 可记录复用 receipt，避免重跑；receipt 必须明确模式是否通过，不将完整且有效记录的差异误称为科学一致。

成本模型使用现有 96 个条件/学习设置组合的实际总输入 tokens 和请求数，不读取正式参考答案或预测。三个已测输入长度锚点分别提供第一 forward（包含 logits）、decode forward 均值、剩余 generation-loop 时间。按条件平均长度分段线性插值；边界外非负线性外推。没有把 aggregate generation 时间伪拆成 prefill/decode。

中心场景的输出长度使用三个开发条件的实测均值插值；保守场景假设每请求 64 输出 tokens、乘 1.5 计算余量；384-token cap 场景为额外压力估计。后两者均为规划假设，并非统计置信区间或耗时保证。SFT 使用基础模型速度作为临时代理，不声称已测得 adapter 推理速度。没有通过的优化不进入生产成本节省估计。

四小时 allocation、启动成本、结束余量、打包效率和双 worker 可用率均是待批准的规划参数。allocation 数量为聚合估计，尚未在原 13,906 atomic units 上验证精确边界打包。条件平均值不足以描述长度尾部；少量 P3 开发样本不能建立其他 schema/corpus 的直接测量证据。保存逐条件、按实体层级、语料和学习设置的结果，保留单 worker 与理想/现实假设下双 worker 场景。
