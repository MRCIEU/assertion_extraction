# CPU checks

Tests the schema rules, the parser, resume, and scoring without loading a model.

Method: Pytest against the package. Synthetic rows are marked as synthetic. A passing test is not a model score.

| File | Covers |
| --- | --- |
| test_study_rules.py | Schema and split rules |
| test_round5_parse.py | Legal, empty, and illegal answers |
| test_round6_resume.py | Intact batches and a second process record |
| test_round2.py through test_round4_cpu.py | Earlier CPU contracts still in force |

Gold inside a prediction file is ignored. The candidate table is the gold source.

`test_resource_accounting.py` 是 Stage 4D 的合成 CPU 回归测试，覆盖审批、统一预算、跨进程预留、提交不确定性、Slurm 记账、工作量估算和完整矩阵分波。可以用标准库 unittest 单独运行；不会提交作业或加载模型。具体命令见 [资源记账说明](../docs/resource_accounting.md)。
