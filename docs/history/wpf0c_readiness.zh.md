# WP-F0C：独立 BiomedBERT 硬件验收

继承正式准备 68be9fe 和 WP-F0 a727536，使用独立分支/执行目录，不修改已排队 Qwen 作业。正式24条件训练/评价仍未授权。

## 科学实现审核

- 模型：固定 BiomedBERT e1354b7，完整 encoder 和共享实体分类头、多标签谓词头均可训练。AdamW lr2e-5，weight decay0.01（bias/norm除外），betas0.9/0.999，epsilon1e-8；10epoch，micro1/accum16，11710步完整线性调度，10%warmup，clip1，seed13。
- 源文与完整 schema 分别以512token窗口、64token重叠编码；不截断。重叠 token 表征先平均，所有已提供 mention 内 token 平均，再在各实体的 mentions 间等权平均。A/B 即使没有共同窗口，也由各自跨窗口汇总的向量进入同一候选的联合 heads。源文/schema context 各占一半。
- 模型没有跨窗口 token 级自注意力；远距离联系依靠候选汇总。这是与 Qwen 的方法差异，不能解释为隔离的架构因果效应。相同字符 mention 去重，部分 token 边界扩展沿用已冻结清单，不能称为字符级无损表示。
- E0 单一实体类的 CE 为0且类型准确率不具判别意义；谓词 BCE 仍适用。空关系为全零正标签向量，多标签保留；金标准仅供监督/评分，不进入源文或定义编码。
- 训练采用 BF16 autocast、FP32主参数，预测FP32。完整窗口梯度计算可能成为显存限制，硬件测试前不声明已通过。

## 固定测试和授权

三个条件 E0/P0、E2/P3、E5/P3 各16开发候选；同候选跨条件对应。E2/E5各48训练呈现、3完整优化器步；E5从step2新进程恢复并再执行step3的16次呈现；E0两次前向/反向、不更新参数。合计114训练呈现、7更新、48主推理和8开发选择前向。全部使用train/dev，固定人口的严格分母和共同空间评分留存。

使用现有 canonical training unit 内 development forward 接口，开发推理计入requests，不伪造生成token；E0显式bounded backward-only允许0更新。一个最多3600GPU秒allocation，无递归提交。两次allocation尝试总额也不得超过3600；归属WP-F0总10800、项目21600、并发2、原到期时间。WP-F0C取代尚未提交的旧C/C_eval探针，保留旧文件供审计。以后任何WP-F0新增预留都应使用含嵌套预算校验的本版本控制器；正在排队的旧Qwen清单及代码不改。

当前选择已确认机构权限和实际显存证据的RTX3090；20GB A100 MIG在模型规模上值得另作容量评估，但本次不把父GPU名称当可用显存、不创建无绑定替代profile、不绕过两个活动预留。无需为C申请整卡A100。

## 保存与恢复

权重和新训练状态均使用weights_only=True受限加载。NumPy RNG数组保存为原生整数列表，恢复时重建uint32，模型/优化器/调度/RNG/cursor分别校验。与不中断step3比较，先报告精确哈希；loss atol/rtol1e-5，FP32参数atol1e-7、rtol1e-5；cursor、输入顺序、RNG、scheduler、optimizer要求精确一致。容差不在观察差异后放宽。

开发选择使用原有positive micro-F1接口，固定四例只验证接口，不模拟完整epoch或宣称正式最优checkpoint。E5step2选定候选后不中断执行step3作恢复参考；主要推理使用选定step2。E2使用step3。E0输出只为未训练head边界检查，不作准确性结论。

## 验收和成本

源码入口wpf0c_runtime复用formal模型、loss、checkpoint、评价函数及ResourceLedger；不是新的科学backend或预算控制器。记录每window实际forward（含训练重计算）、候选/step时间、显存、host RSS、初始化、checkpoint字节和读写时间。正式成本读取既有24条件窗口统计，通过wpf0c_cost计算10epoch训练、10次逐epoch开发、最终开发、test、BC8和checkpoint开销，明确测量锚点与外推；未有实测时不得填写虚构GPU小时。

默认不做可选batch2探索：先取得batch1基线，当前缺少大batch科学等价验收，不为填表扩展运行。所有CPU测试为合成/模型无关；只有GPU完成记录能确立硬件验收。
