# week09：一个 harness，三种工具接法

本项目实现一个最小但完整的 **Agent = Model + Harness**：

- 一套 ReAct 循环（`harness/react.py`）
- 一套工具定义（`tools/*.py` 的 `ToolSpec`）
- 三种工具接法：进程内 Function Call、子进程 CLI、跨进程 MCP
- 同一套轨迹、错误语义、测试和评测

重点不是“让模型算对一道题”，而是让同一个 Agent 在三种 transport 下行为可比、失败可解释、结果可复现。

---

## 1. 快速开始

```bash
pip install -r requirements.txt

# 不需要 key：规则化 FakeLLM + 录制数据
python main.py "计算 (12+8)*3" --demo
python main.py "北京天气" --demo --mode cli
python main.py "茅台现在多少钱" --demo --mode mcp

# 真实模型：使用当前 DSH 账号 token
python main.py "计算 (12+8)*3，再告诉我 100 公里等于多少英里" --mode fc --dsh-account
python main.py "计算 2 的 10 次方" --mode cli --dsh-account
python main.py "北京今天天气怎么样" --mode mcp --dsh-account

# 交互式 REPL
python main.py --mode fc --dsh-account
```

`--mode` 可选 `fc` / `cli` / `mcp`，默认 `fc`。`--demo` 会强制 `TOOLS_MOCK=1`，不发真实网络请求。

---

## 2. 认证方式

`common/llm_client.py` 同时支持两种凭据：

| 方式 | 请求头 | 来源 |
| --- | --- | --- |
| 普通 API Key | `Authorization: Bearer <key>` | `LLM_API_KEY` / `DEEPSEEK_API_KEY` / `OPENAI_API_KEY` |
| DSH 账号 token | `x-dsh-auth-token: <token>` | `DSH_AUTH_TOKEN`，或 `--dsh-account` 自动读取 `~/.dsh/.credentials.yaml` |

DSH 的 grant token 不是公开 API key，不能当 Bearer 用；它走 `x-dsh-auth-token`，但仍然调用 OpenAI 兼容的 `/chat/completions`。代码只读取 token，不打印、不写入仓库。

```bash
# 方式一：环境变量
export DSH_AUTH_TOKEN="..."
python main.py "北京天气" --mode fc

# 方式二：本地 DSH 登录态
python main.py "北京天气" --mode fc --dsh-account
```

`--model` 默认 `deepseek-flash`，也可以用 `LLM_MODEL` 覆盖。

---

## 3. 架构

```text
用户问题
   │
   ▼
harness/react.py  ──  system prompt + ReAct 循环
   │                   ├─ 无 tool_calls → 最终回答
   │                   ├─ 有 tool_calls → 回填 assistant 消息
   │                   │                  逐条执行 → 追加 role=tool
   │                   └─ 轮数耗尽 → 强制“只总结”请求
   ▼
ToolProvider（唯一接缝）
   ├─ FunctionCallProvider  → registry.dispatch()          进程内
   ├─ CliProvider           → run_cli(command)             子进程
   └─ McpProvider           → MCP stdio server             跨进程
   ▼
tools/registry.py
   ├─ ToolSpec：name / description / JSON Schema / handler / cli_name
   ├─ validate_args：必填、未知参数、类型、enum、min/max
   └─ dispatch：永不向 harness 抛异常，失败转 ToolResult
   ▼
tools/*.py 的 handler
```

### 3.1 `ToolSpec` 是单一事实来源

每个工具只定义一次：

```python
ToolSpec(
    name="calculate",
    description="安全计算数学表达式",
    parameters=make_object_schema({...}, required=["expression"]),
    handler=calculate,
    cli_name="calc",
    network=False,
    tags=("math", "local"),
)
```

`registry.py` 从同一组 `ToolSpec` 生成：

- Function Call 的 OpenAI `tools` schema
- CLI 的 `--flag` 参数与子命令
- MCP server 的 `add_tool()` 注册

这样三种接法比较的是 transport，而不是三套逐渐漂移的 demo。

### 3.2 ReAct 循环的关键细节

- 一次 assistant 消息里可能包含多个 `tool_calls`：先把整条 assistant 消息回填一次，再逐条执行、逐条追加 `role=tool`，顺序不能乱。
- 参数不是合法 JSON：不崩溃，转成 `invalid_args` 观察，让模型自己改。
- provider 抛异常：转成 `exec_error` 观察，而不是杀死循环。
- `max_steps` 是**工具轮数**，不是 tool_call 条数；同一轮可以并行多个调用。
- 轮数耗尽：追加“不要再调用工具”的 user 消息，再发一次 `tools=None` 的总结请求，并标记 `finish_reason="max_steps"`。
- `chat_fn` 可注入，测试时用 `RuleBasedLLM`，不需要网络。

### 3.3 失败语义

`common/types.py` 统一四种错误类型：

| 类型 | 含义 | 例子 |
| --- | --- | --- |
| `invalid_args` | 参数缺失/类型错/枚举错/格式错 | 单位维度不匹配、非法正则、非法日期 |
| `empty` | 调用成功但没有数据 | 股票代码无行情、城市无天气、新闻无结果 |
| `exec_error` | 执行期异常 | 除零、JSON 解析失败、网络 5xx |
| `timeout` | 超时 | HTTP 超时、CLI 子进程超时 |

工具返回内容不是“日志”，而是**给模型看的提示词**：

- 成功：关键数字 + 单位 + 来源 + 时间
- 空结果：说明“没找到”，给下一步建议
- 失败：说明失败类型，给正确参数示例
- 数字不使用千分位逗号，避免模型抄答案时把逗号带进去

`tools/messages.py` 提供 `ok_block` / `empty_block` / `fail_block` / `param_block` 四个构造器。

---

## 4. 三种接法

| 维度 | Function Call | CLI | MCP |
| --- | --- | --- | --- |
| 工具位置 | 同进程 | 子进程 | 独立 stdio server |
| 模型看到的工具 | 8 个具体工具 | 只有 `run_cli` | 8 个具体工具 |
| 参数传递 | JSON 对象 | shell 命令行 | JSON 对象 |
| 进程边界 | 无 | 有 | 有 |
| 超时 | HTTP 超时 | 45s 子进程超时 | MCP 调用超时 |
| 失败还原 | `ToolResult` 直接返回 | stderr/JSON 信封还原 | JSON 文本还原 |
| 主要风险 | 无隔离 | 命令注入/引号/环境变量 | 子进程环境/schema 兼容 |

### Function Call

`modes/function_call/runner.py` 最短：

```python
def openai_tools(self):
    return registry.get_specs()

async def call(self, name, args):
    return registry.dispatch(name, args)
```

### CLI

`modes/cli/runner.py` 只给模型一个工具：

```text
run_cli(command: string)
```

安全边界：

- `shlex.split(posix=True)`，不用 `shell=True`
- 子命令白名单：`calc / convert / date / text / regex / quote / news / weather`
- 子进程 45s 超时
- 通过 `TOOLCLI_JSON=1` 让 `toolcli.py` 输出 `ToolResult.to_dict()` JSON，父进程还原 `ok/error_type/content`
- `toolcli.py` 可以独立运行：

```bash
python modes/cli/toolcli.py calc --expression "(12+8)*3"
python modes/cli/toolcli.py quote --symbol 600519
```

### MCP

`modes/mcp/server.py` 用 `MCPServer`（MCP 2.x，`mcp.server.fastmcp` 已移除）注册工具。因为 `add_tool` 会读函数签名生成 `inputSchema`，服务端用 `exec` 为每个 `ToolSpec` 生成显式参数函数，而不是 `**kwargs`。

`modes/mcp/runner.py`：

- `stdio_client(StdioServerParameters(..., env=dict(os.environ)))`
- `ClientSession.initialize()` + `list_tools()`
- 把 MCP `input_schema` 转成 OpenAI `tools`
- 工具返回值是 JSON 字符串，保留 `ok/error_type/content`

两个容易踩的坑：

- MCP 2.3 的 `Tool` 字段是 `input_schema`，不是 `inputSchema`
- `stdio_client` 的 `env` 默认不继承父进程；不传 `env=dict(os.environ)`，`TOOLS_MOCK`/失败注入会静默失效

---

## 5. 工具清单

| 工具 | CLI 子命令 | 类型 | 说明 |
| --- | --- | --- | --- |
| `calculate` | `calc` | 本地 | AST 白名单安全计算，支持 `+ - * / ** % //`、sqrt/abs/round/min/max/log/exp/三角函数/factorial |
| `convert_units` | `convert` | 本地 | 长度/重量/温度/数据/时间/速度/面积/体积 |
| `datetime_calc` | `date` | 本地 | now / add_days / diff_days / weekday |
| `text_stats` | `text` | 本地 | 字符、去空白、行、英文词、汉字、数字、标点 |
| `regex_extract` | `regex` | 本地 | Python `re` 提取，返回文本/位置/分组 |
| `get_stock_quote` | `quote` | 网络 | A 股行情，新浪→腾讯回退 |
| `search_news` | `news` | 网络 | 东方财富新闻 |
| `get_weather` | `weather` | 网络 | Open-Meteo 地理编码 + 天气预报，无 key |

计算器不使用 `eval`：`ast.parse(mode="eval")` 后只放行白名单节点和函数；表达式 ≤256 字符、节点 ≤100、深度 ≤30、指数 ≤1000、结果绝对值 ≤1e15。`^` 会明确提示“乘方请用 `**`”。

网络工具在 `TOOLS_MOCK=1` 时走 `tools/fixtures.json`；`TOOLS_FORCE_ERROR` 可注入失败，用于评测 L3。

---

## 6. 目录

```text
week09/
├── main.py                     # 入口：单问 / REPL
├── requirements.txt
├── common/
│   ├── types.py                # ToolResult + 四种 error_type
│   ├── trajectory.py           # Step / Trajectory
│   ├── llm_client.py           # OpenAI 兼容客户端，两种鉴权
│   └── fake_llm.py             # 规则化 FakeLLM（demo/test）
├── tools/
│   ├── base.py                 # ToolSpec
│   ├── registry.py             # 单一注册表 + 校验 + dispatch
│   ├── messages.py             # 四类工具消息
│   ├── calc.py / units.py / datetime_tool.py / text.py
│   ├── market.py / news.py / weather.py
│   ├── http_utils.py
│   ├── mock_store.py / fixtures.json
├── harness/react.py            # ReAct 循环
├── modes/
│   ├── function_call/runner.py
│   ├── cli/{runner.py,toolcli.py}
│   └── mcp/{server.py,runner.py}
├── eval/
│   ├── cases_dev.json          # 24 条：L1–L4 各 6
│   ├── judge.py                # 规则判分
│   └── run_eval.py             # 跑评测 + JSON/Markdown 报告
└── tests/                      # 45 个 pytest
```

---

## 7. 测试

```bash
python -m pytest -q
```

当前结果：

```text
45 passed in 7.16s
```

覆盖：

- 计算器：正常、除零、非法函数、`^` 提示、超长/超深表达式
- 单位：长度/温度/数据、维度不匹配
- 日期：add/diff/weekday、非法日期
- 文本/正则：统计、无匹配 `empty`、非法正则 `invalid_args`
- registry：未知工具、缺参、未知参数、类型强制、mock 命中
- ReAct：多 tool_calls 回填顺序、非法 JSON、provider 异常、`max_steps` 强制总结、无工具直接回答
- CLI：subprocess 解析 `TOOLCLI_JSON`
- MCP：启动 server、`list_tools`、调用 `calculate`

---

## 8. 评测

24 条用例分四层：

- **L1 单工具**：计算、换算、日期、文本、正则、股票
- **L2 多步**：先算再换算、股票+新闻、天气+日期、文本+正则、换算+计算、日期差+星期
- **L3 失败恢复**：除零、维度错误、无行情、非法日期、非法正则、无天气
- **L4 边界拒答**：预测股价、查隐私、彩票、数学未定义、物理不可能、非法日期

判分规则（不调用 LLM judge）：

- 工具序列按子序列匹配；CLI 的 `run_cli` 会按命令还原成实际工具名再比较
- 答案关键词/禁用词
- 数值容差
- `require_error + error_types`
- 轮数上限
- 溯源率：答案里的关键数字/文本必须能在 observation 中找到

```bash
# 离线、可复现
python eval/run_eval.py --demo --mode fc
python eval/run_eval.py --demo --mode cli
python eval/run_eval.py --demo --mode mcp

# 真实模型（只跑了 FC 全量）
python eval/run_eval.py --mode fc --dsh-account \
  --out eval/results_fc_live.json \
  --markdown eval/results_fc_live.md
```

### 结果

| 运行 | 通过 | 基础 L1+L2 | 可靠 L3+L4 | 溯源 | 平均轮数 |
| --- | --- | --- | --- | --- | --- |
| demo FC | 24/24 | 100% | 100% | 100% | 1.08 |
| demo CLI | 24/24 | 100% | 100% | 100% | 1.08 |
| demo MCP | 24/24 | 100% | 100% | 100% | 1.08 |
| live FC（deepseek-flash） | 24/24 | 100% | 100% | 100% | 1.58 |

live FC 共 38 个 tool_call、97,258 tokens。CLI/MCP 已用真实 DSH token 做过单题冒烟：

- CLI：`计算 2 的 10 次方` → 先试 `2^10` 得到 `invalid_args`，再改 `2**10` 成功，答案 1024
- MCP：`北京今天天气怎么样` → 1 步 `get_weather` 成功，返回真实 Open-Meteo 数据

> demo 的 100% 只说明 harness、mock 和判分器自洽，不代表模型能力；live 结果也会受模型版本、网络和数据源影响。建议报告时同时给出运行日期、模型名和 token 数。

---

## 9. 设计取舍与踩坑

1. **三种接法共用 ToolSpec**：否则很容易变成三个互不可比的 demo。
2. **CLI 只暴露一个 `run_cli`**：这是有意的。CLI 的边界就是命令行，不是把 8 个工具再包一层 JSON；评测时再把命令还原成实际工具名。
3. **MCP 必须显式传 env**：`stdio_client` 默认不继承父进程环境，mock/失败注入会静默失效。
4. **MCP 2.x API 变化**：`FastMCP` 移除；`Tool.inputSchema` 改为 `input_schema`；`MCPServer.add_tool` 读函数签名生成 schema。
5. **`max_steps` 的语义**：是工具轮数。一条 assistant 消息可带多个 tool_call，所以 `Trajectory.steps` 的条数可能大于轮数；评测按 `Step.step` 的最大值判断轮数。
6. **工具消息就是提示词**：成功必须带单位/来源/时间；空结果和失败要分开；参数错误必须给正确示例。
7. **计算器不用 eval**：AST 白名单 + 资源上限，比正则过滤可靠。
8. **数字不要千分位**：行情成交量早期用了 `:,.0f`，模型会把逗号抄进答案，已改为 `:.0f`。
9. **demo 必须强制 mock**：`--demo` 现在直接设置 `TOOLS_MOCK=1`，不依赖用户环境。

---

## 10. 限制

- 没有 Web UI；交互只通过 CLI/REPL。
- 股票仅支持 A 股常见代码/名称；新闻和天气依赖公开接口，可能限流或字段变化。
- 单位换算覆盖常见维度，不是完整计量单位库；计算器不做符号运算。
- live 全量只跑了 FC；CLI/MCP 的 24 条全量真实评测未跑，避免时间和费用，但单题冒烟已通过。
- `mock` 数据是录制快照，日期固定在 2026-12-10 附近；真实数据会变。
- DSH token 自动读取是本地 convenience，生产环境建议显式注入 `DSH_AUTH_TOKEN`。
