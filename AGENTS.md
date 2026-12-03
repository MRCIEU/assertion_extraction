# 项目工作规则

本文件只约束当前 schema 粒度研究。存储目录里已有的其他材料保持原样。

- 说明和报告使用中文。代码、标识符和代码注释使用英文。
- 不把尚未运行的模型实验写成已经完成的结果。
- 正式实验矩阵保持未授权。研究者另行授权的有限冒烟只能写入独立的 smoke 目录，不能当作正式结果。
- 不训练神经网络，不加载预训练权重做推理，不提交 GPU 作业，不下载完整权重，不调用付费模型接口。
- 不读取、打印或记录密钥。不修改 shell 启动文件、共享 Conda 环境或其他项目。
- 不删除意外发现的文件。不执行 git add、commit、push，也不建立预注册标签，除非研究者明确要求。
- 不根据预测表现修改分类、输入或评价规则。
- 合成材料必须标明 synthetic，并且不写入正式结果目录。
- 改名对照在研究者确认前保持草稿。
- 代码完成、真实数据验证和模型实测分开记录。

## 已明确授权工作包内的技术执行

研究者明确批准的工作包，其科学边界、机构许可、累计资源上限、并发、有效期和尝试次数优先于上述默认禁止执行规则。常规启动器修正、最小技术修复、定向测试、执行身份重新绑定和有界失败恢复，在包内授权范围内自主完成，不逐个请求研究者批准。

执行身份、manifest、修复原因及每次实际资源消费必须自动记录；所有预留、提交和结算继续经过 canonical ResourceLedger。成功验收的科学输出必须复用；不得无改动重复失败尝试。新科学设计、机构访问权限、资源边界变更、尝试次数耗尽或真实未解阻塞才需要研究者介入。包外历史审批要求不变，不能将某次工作包许可扩展至其他工作。

## Scientific terminology and research documentation

Use the [scientific terminology guide](docs/scientific_terminology.md), [code documentation conventions](docs/code_documentation.md) and [reporting guide](docs/scientific_reporting.md) for future contributions. Research-facing repository documentation is written in clear academic English; conversational handoffs may remain in the researcher's preferred language. Prefer descriptive scientific names, established terminology and paragraph-based explanations. Separate scientific findings from implementation readiness, model execution validation and computational performance assessment.

Keep terminology consistent across code documentation and reports. Define technical abbreviations at first use. Avoid unnecessary new stage numbers, work-package abbreviations and invented terms. Preserve historical identifiers, command paths, frozen manifests, serialised contracts and accepted evidence for reproducibility; descriptive prose does not authorise their renaming. The [responsibility map](docs/repository_organisation.md) records the implemented physical organisation and compatibility requirements.

These documentation rules do not weaken any privacy, research-integrity, resource-governance or execution-authorisation requirement above. Documentation or policy acceptance does not grant model execution, acquisition, historical cleanup, transfer or resource authority. Do not modify active execution checkouts or submitted scripts for terminology changes.

## Maintained scientific architecture

New modules, functions and scripts must describe their scientific or computational responsibility. Place implementation in the packages documented in `docs/repository_organisation.md`; do not create new stage-number or work-package namespaces. Use snake_case functions/modules, PascalCase classes and explicit units for measured quantities. Keep arbitrary A/B/C keys only where frozen configurations or historical artifacts require them. Reuse the existing implementation rather than maintaining parallel scientific pipelines.

Research documentation and module README files use academic English, with connected paragraphs as the default. Reports lead with the research question, methods, actual results, interpretation and limitations; detailed execution receipts remain separate and private. Never describe unavailable support/completeness results as completed certainty measurements.

When relocating code, preserve legacy import, command and serialized-object paths with small redirects, update the compatibility map, and run model-free identity and recovery tests. Never rewrite frozen scientific identities or alter active execution checkouts for naming changes. Private installation locations belong in explicit external bindings, not source or public documentation. Publish generic code only when authorised; ledger mutation, model execution, acquisitions and historical asset cleanup retain their separate approval requirements.
