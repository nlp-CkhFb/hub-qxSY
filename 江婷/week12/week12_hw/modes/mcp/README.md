# MCP 模式

工具以 MCP 协议（stdio JSON-RPC）暴露成一个独立进程，客户端 `list_tools` 自动发现。
加工具只改 `server.py`，Agent 侧一行不动——这就是协议标准化的价值。

## 运行

```bash
export LLM_API_KEY=sk-xxx TAVILY_API_KEY=tvly-xxx
python main.py "帮我查下 ICD-11 中文版是什么时候发布的" --mode mcp
```

## 关键点

- MCP 返回默认只有文本：`server.py` 的 `_wrap()` 把 ok / error_type / content 序列化成 JSON 串，
  否则「查不到」的失败态会在协议层丢失，Agent 会误当成「查到了但没内容」。
- 依赖 `mcp>=1.2.0,<2`（老师代码是 v1 的 `FastMCP` API，2.x 会报模块找不到）。
