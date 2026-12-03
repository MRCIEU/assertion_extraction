# Stage 4B：Qwen3-8B 准备接口

本接口只处理 `Qwen/Qwen3-8B` 的 `b968826d9c46dd6066d109eabc6255188de91218` 修订版。模型资产、机器路径、执行配置及验证报告均保存在 Git 仓库之外。Stage 4A 的 schema、任务和最终 prompt manifest 由该阶段负责。

## 获取与身份校验

`schema_study.model_preparation` 只依赖 Python 标准库。`plan` 从官方 revision API 的已保存 metadata 生成固定 15 文件清单；拒绝不同模型、修订版、额外文件、缺失文件及超过 20 GB 的清单。实际快照为 16,397,461,266 字节，包括 5 个 safetensors 分片。

```bash
python -m schema_study.execution.model_preparation plan "$UPSTREAM_METADATA" "$EXPECTED_MANIFEST"
python -m schema_study.execution.model_preparation acquire "$EXPECTED_MANIFEST" "$CHECKPOINT_DIR"
python -m schema_study.execution.model_preparation verify "$CHECKPOINT_MANIFEST" "$CHECKPOINT_DIR"
```

下载前仍须核对用户配额及获批传输方式。下载命令持有目标目录排他锁，默认限时 2700 秒；逐文件校验上游大小及 LFS SHA-256 或 Git blob SHA-1，同时计算全部文件的本地 SHA-256。已有正确文件直接复用，已有错误文件阻止继续；不覆盖其他下载。网络中断时移除本次未完成临时文件，已校验文件保留；再次调用复用这些文件，不重复下载整个快照。完整成功后才生成 `checkpoint_manifest.json`。不进行远程代码执行或张量加载。

## 环境

`environments/prepared_qwen.yaml` 记录实际验证环境，不能解释为历史 `pyproject.toml` 已全部满足。使用外部环境激活文件设置 Python 路径、`PYTHONNOUSERSITE=1`、仓库 `src` 路径及 HF 离线标志。共享环境未修改，未安装框架、驱动或 vLLM。机器路径和完整审计另存于 BP1。

CPU 环境可检查库导入和 Qwen3 类是否可用；不能证明 GPU 驱动、BF16 执行、显存或 LoRA 注入已经通过。两项无关共享包的 `pip check` 冲突已在环境记录中保留，不能称整个共享环境依赖完全无冲突。

## 离线配置和未来执行

```python
from pathlib import Path
from schema_study.prepared_qwen import execution_configuration

configuration = execution_configuration(
    Path(checkpoint_directory), Path(checkpoint_manifest), seed=13,
)
```

配置使用一个显式 seed。固定 BF16、无量化、同一 checkpoint/tokenizer、`local_files_only=True` 和 `trust_remote_code=False`。LoRA 沿用现有实现的 rank 16、alpha 32、dropout 0.05、七个 projection 模块和学习率 1e-4。训练步数、batch、资源预算、科学任务和调度控制不在本接口内。

`load_tokenizer(configuration)` 只加载 tokenizer，重新核验 tokenizer 文件并记录库版本、chat template SHA-256 及快照身份。

`load_verified_model(configuration)` 是未来 GPU 执行的显式入口，Stage 4B 不调用。它先重新校验所有 checkpoint 文件，再使用本地 safetensors 和 BF16 加载；调用方负责已分配 GPU 的验证和设备放置。后续训练可复用 `production_lora.attach_lora(model)`。现有历史加载函数不自动改道；集成方必须显式选择新接口，不能误用旧机器路径或旧的在线加载入口。

## CPU 渲染与 token 工作量

```python
from schema_study.prepared_qwen import load_tokenizer, render_tokens

tokenizer, identity = load_tokenizer(configuration)
row = render_tokens(tokenizer, messages, assistant=None)
# row["rendered_prompt"] 为实际模板文本，row["input_ids"] 为实际 token IDs。
# 提供 assistant 字符串时，返回兼容 production_lora.collate_rows 的监督边界。
```

消息仅允许一条 user，或 system 后接一条 user；没有 few-shot 示例。始终传入 `enable_thinking=False`。保留模板给出的 assistant generation prefix，不截断、不自动加第二组 special tokens，不估算词数。SFT 完整模板必须以 generation prompt token 序列为前缀；无法对齐时明确失败，不猜测标签边界。返回 target token 数包含模板 EOS 和其后的模板换行，应与训练序列保持一致。

未来 Stage 4A 可通过适配器提供以下 JSONL；这不是对 Stage 4A 科学任务合同的修改：

```json
{"request_id":"synthetic-1","messages":[{"role":"user","content":"Synthetic example."}]}
{"request_id":"synthetic-2","messages":[{"role":"system","content":"Synthetic fixture."},{"role":"user","content":"Synthetic example."}],"assistant":"synthetic answer"}
```

```bash
python -m schema_study.extraction.prepared_qwen "$EXECUTION_CONFIG" validate-tokenizer "$VALIDATION_REPORT"
python -m schema_study.extraction.prepared_qwen "$EXECUTION_CONFIG" count "$PROMPT_ADAPTER_JSONL" "$TOKEN_COUNTS_JSONL" "$TOKEN_SUMMARY_JSON"
```

输出逐条 prompt、target、total token 数，并汇总总量与最大长度，记录 tokenizer 身份。request IDs 仍可能属于研究数据，输入和输出必须留在批准的研究存储中。失败不发布半成品计数文件；已存在输出不覆盖。重复 request ID、未知字段、few-shot、无效消息和不匹配的监督边界均失败。

验证命令使用明确标注的合成内容，核验 special tokens、非思考 assistant prefix、EOS、重复 tokenisation 与训练前缀。真实 token 工作量须等待 Stage 4A 最终 prompt manifest，不能从合成样例推算实验用量。

## 验证及后续边界

```bash
PYTHONPATH=src python -m unittest discover -s tests -p test_model_preparation.py -v
```

合成测试不调用模型加载函数，也不构造神经网络。GPU smoke 仍需最终科学输入和 prompt、单 seed 的执行合同、资源及预算检查，以及分配后验证驱动、设备、BF16、显存、LoRA trainable 参数及一次受限 forward/backward。此阶段不自动提交 GPU 工作。

官方来源：[固定修订版](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218)、[对应模型说明](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/README.md)、[Transformers 离线说明](https://huggingface.co/docs/transformers/v4.56.1/installation)、[PEFT LoRA 配置](https://huggingface.co/docs/peft/v0.17.0/en/package_reference/lora)。
