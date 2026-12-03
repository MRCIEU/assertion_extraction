# 可选实体层级构造与恢复代码整合

本实现提供候选构造和 CPU 审核接口，不改变历史 `mesh_ancestor_v1`、E0–E8、主谓词定义、模型设置或实验身份，也不批准新主 schema 或模型实验。研究输入、资源快照、候选赋值、统计、图和运行配置均保存在外部获准存储。仓库不包含本次研究结果。

## 来源清单与迁移范围

| 来源组件 | 维护位置 | 状态与理由 |
|---|---|---|
| 恢复阶段最终 `recover_assets.py` | `asset_recovery.py`；`scripts/recover_assets.py` | 迁入安全路径、精确成员选择、校验与不覆盖发布逻辑；机器路径改为调用者提供的 protected roots。历史 manifest 格式保留。 |
| 实际 archive metadata 适配器 `real_metadata.py` | `archive_metadata.py` | 迁入严格 index/ledger 格式与一致性检查。库存不是解压授权；私有 manifest 不迁入。 |
| 修正 optional mention split 后的最终 validator | `validation.mention_identity_reasons`、`frozen_inputs.validate_records` | 显式 split 冲突仍失败；缺失字段由 document 与 split 表共同核验。预期分布和校验 E 级由调用者提供；旧 E8 合约不用于批准新 schema。 |
| 最终 schema validity 分析 `analyse.py`、`clarify_entropy.py` | `partition_measures.py`、`hierarchy_audit.py` | 将加权 bits、真嵌套、显示区分、关系统计和固定 count baseline 抽成通用 API；旧 natural-log granularity API 保持不变。旧科研表作为外部回归 oracle。 |
| 最终报告和 QA `report_and_plot.py`、`qa_finalize.py` | `hierarchy_reporting.py`；既有 `reporting.save_figure` | 迁入外部报告、图和完整性检查；不提交旧数值结果或数据路径。 |
| 旧批次 launcher、failed attempts、旧 analysis 目录 | 不迁入 | 环境/账号 adapter 与失效中间态留外部；历史最终报告不由旧 attempt 替代。 |
| provisional pilot、prompt draft、source contract、recovery manifest、asset catalog | 不迁入 | 未授权的实验提案或私有来源元数据不是本次公共代码接口。 |

具体来源绝对路径、文件 hash、失败与最终尝试的对应关系由获准存储中的 `SOURCE_INVENTORY.PRIVATE.json` 记录；本表仅记录可公开的组件关系。迁移并不逐字复制旧研究脚本：旧共享模块被复用，机器环境和数据实例被参数化。

## 复用已有架构

- `entity_hierarchy.mesh_chain` 提供既有 MeSH 科学分支过滤；候选使用全部获准路径，历史选择函数不改。
- `entity_classification` 读取 MeSH；`classification_resources` 追加显式 Gene/HGNC/SO reader，原 API 不变。
- `inputs.MentionView` 与 `_render_views` 对同一冻结窗口逐条重渲染；V1 必须与冻结视图完全相同。
- `input_acceptance`、`validation` 复用已有输入验证规则；`paths.get_paths` 阻止输出进入代码树。
- `granularity`、`measure_granularity` 的旧单位/协议不改，新增 `partition_measures` 明确统一 bits，避免隐式改写旧结果。
- `representation_readiness` 的实际输入变化思想保留；不调用需要模型 tokenizer 的 `qwen_workload`，因此字符长度只作为文字复杂度指标。
- 旧 schema 和 experiment/model 配置不修改；候选 recipe 和训练校准后映射只在私有外部输出，待研究者决定是否建立新实验身份。

## 构造合约

`Category` 分离 ontology identity 与 model-facing display。显示只包含可解释的 native、关系轴和类别名，不附个体 ID 或完整祖先串。MeSH 排除被分类概念自身，显式保存多路径 facet；HGNC 是重叠家族轴，NCBI biotype 是 locus 轴，均不推断 gene/protein mention 的实际分子形态。

`project_local` 只在训练概念上拟合整组父类分裂证书，不接受跨旧父类的子类、显示冲突或纯改名；dev 只应用已有证书。此操作保证训练参考的嵌套，不保证完整生物分类互斥。回退父类不能自动解释为剩余生物子类。

`calibrated_schedules` 并列 semantic round、category count、absolute bits、relative bits 的实际可达事件；不做性能优化，不强制相同类别数或深度。候选参数权重缺失视为 0；相对信息零分母保持未定义。所有方法都报告频率加权贡献与 native 宏平均平衡，避免总体熵掩盖稀少类型。

`hierarchy_audit` 仅使用 train 构造，dev 描述；test/BC8 不参与。fixed-window 渲染全体 train/dev，保存跨版本摘要和 V1 逐条件兼容性；仅输入相等尚不足以证明不同模型/prompt/谓词条件可复用。

## 执行

先在获准环境使用 `environments/hierarchy-cpu.yaml` 或现有兼容环境。无需安装项目默认的 neural/tokenizer 依赖；可以设置 `PYTHONPATH` 指向 checkout 的 `src`。不得在 login node 执行研究数据扫描。

```sh
python -m schema_study.execution.resource_download --manifest /approved/public_manifest.json --output /approved/public_resources
# 上一命令是 dry run；明确授权的公开元数据获取才加 --execute。
python -m schema_study.representation.hierarchy_audit --storage /approved/storage \
  --concepts /approved/frozen/concepts.jsonl --prepared /approved/prepared \
  --contexts /approved/frozen/contexts.jsonl --resources /approved/public_resources \
  --baseline /approved/prior_audit --output /approved/new_analysis
python -m schema_study.representation.hierarchy_reporting --analysis /approved/new_analysis
```

分析和报告命令要求 CPU Slurm allocation；资源下载需要显式 HTTPS 文件、许可、逐文件 byte cap，禁止 query/credential URL、覆盖目标和代码树输出。没有隐式外部查询或大资源下载。传入的新输出目录必须不存在。完整环境、资源 checksum 与版本、训练键、构造函数源码 hash 留在运行 provenance；任何 dev 指标不决定 schema。

## 测试与已知界限

合成测试覆盖安全解压、元数据接口、最终 frozen-input 合约、split 缺省/冲突、DAG 多父、跨划分、显示冲突、训练专属校准、零分母/零权重、公开资源 reader 与下载上限。真实运行必须额外通过旧渲染/熵 oracle 和输入不变检查；不把合成测试当真实科研验证。旧完整测试套件的一些测试固定历史机器、模型权重路径，不应为运行该套件下载模型或启动实验。

报告中的 defined vocabulary 是训练实例化的类别签名，不是整本 ontology 的类数。未恢复资源的 coverage 是未评估，不是零。PRO/InterPro/GO 的语义与映射可行性须独立审查；未作蛋白/isoform 或功能知识的隐式补全。图在获准存储生成并做文件/数值 QA，若未人工视觉查看必须明确说明。
