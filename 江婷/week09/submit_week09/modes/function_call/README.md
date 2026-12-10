# modes/function_call —— 进程内函数调用（最短路径）

**一句话定位**：把工具 schema 原样交给模型，模型返回 `tool_calls`，我们在同一个进程里直接调 Python 函数。

**怎么跑**

```bash
python main.py "12 乘以 8 再加 15 等于多少？" --mode function_call
python main.py "(12×8)+15 再除以 3 等于多少" --mode function_call
```

**这一层很薄**：`openai_tools()` 返回 `registry.get_specs()`（6 个计算器工具的 schema），
`call()` 直接 `registry.dispatch()`。没有子进程、没有协议层、没有序列化——所以它最快，也最适合起步。

**代价**：工具清单每轮都要进 prompt，工具越多越贵；schema 写不严谨时模型会「自己凑参数」。
所以 `registry.py` 里每个工具的 `description` 都写清了「什么时候用它」（如 divide 特意注明"除数不能为 0"）。

**产物**：终端打印轨迹；`--json` 输出完整轨迹 JSON。批量评测见 `eval/run_stage_eval.py`。
