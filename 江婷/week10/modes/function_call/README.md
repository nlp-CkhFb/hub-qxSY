# Function Call 模式

把工具 schema（web_search / extract_url）直接交给模型，由模型返回结构化的 `tool_calls`。
这是三种接法里最短路径：模型 → 进程内函数，没有子进程、没有协议层。

## 运行

```bash
export LLM_API_KEY=sk-xxx
export TAVILY_API_KEY=tvly-xxx
python main.py "专病库建设规范最新版的要点有哪些？" --mode function_call
```

## 关键点

- `registry.get_python_schema()` 返回完整的 OpenAI tools schema（含 `function` 外层），
  不能用精简视图 `get_specs()`——那缺外层，服务端会报 `body.tools.0.function: Field required`。
- 工具只有 2 个时，模型几乎不会选错；每个 description 都写了「什么时候别用我」。
