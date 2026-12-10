# modes/mcp —— 跨进程协议（stdio JSON-RPC + 自动发现）

**一句话定位**：把同一套工具包成一个 MCP server 声明出去，客户端连上后 `list_tools` **自动发现**能力——工具不再写进 prompt。

**怎么跑**

```bash
python main.py "根号 144 等于多少" --mode mcp
python main.py "算一下 81 除以 9" --mode mcp

# 单独起 server（由客户端拉起进程是更常见的用法，这里只用于排查）
python modes/mcp/server.py
```

**两个文件的分工**

- `server.py`：用 `FastMCP` 把六个计算器工具声明成 `@mcp.tool()`；返回值统一由 `_wrap()` 序列化成
  `{"ok", "error_type", "content"}`——**MCP 通道默认只传文本**，不这样包装，失败态就丢了。
- `runner.py`：`stdio_client` 拉起 server → `initialize()` → `list_tools()` → 把 MCP 的 `inputSchema`
  转成 OpenAI 的 `tools` 格式（两边本来就是同一套 JSON Schema），然后交给同一个 `run_agent`。

**必须显式传 `env=dict(os.environ)`**：`stdio_client` 默认只给子进程一个过滤后的安全子集，
`TOOLS_FORCE_ERROR` 不在里面——不传的话，评测的 L3 会静默失效（框架已处理，改代码时别去掉）。

**版本坑**：`mcp` 必须 `<2`。2.x 的 `FastMCP` API 与框架不兼容，`requirements.txt` 已钉好。

**代价**：多一层进程/协议与序列化；协议与 SDK 版本差异要盯着。

**产物**：终端轨迹；批量评测见 `eval/run_stage_eval.py --mode mcp`。
