# ARCHITECTURE — 派发子代理的技术方案

## 1. 项目定位

在 week10 「联网搜索 Agent」的最小 harness 上，按第 12 周课件 P18–P22 的子代理设计框架，
实现「主 agent 在运行时派发 subagent」这一工具能力。沿用 week9/10 的结构性结论：
**Agent 循环与工具接入方式无关，换 ToolProvider 即可复用同一套循环**；
新增工具只需在 `tools/registry.py` 一处注册，Function Call / CLI / MCP 三种接法同步生效。

## 2. 六个设计问题 → 代码落点（课件 P18）

| 维度 | 课件结论（P19–P22） | 本实现 | 代码位置 |
|---|---|---|---|
| 初始上下文 | 白纸 / 可选带父对话 | **空白**：只给子角色 system + `task` | `tools/subagent.py` `dispatch_subagent` 构造 `messages` |
| 生命周期 | 同步返回 / 后台通知 | **同步返回**；发 `subagent_start/step/end` 事件 | `tools/subagent.py` `emit`；`main.py` 打印 |
| 预算与深度 | 1 层、限并发与步数 | `MAX_DEPTH=1`、`max_steps=3`（硬上限 5） | `harness/react.py` 常量；`tools/subagent.py` |
| 工具与权限 | 只减不增 | `CHILD_TOOLS = {web_search, extract_url}` | `tools/registry.py`；`dispatch_child()` 白名单校验 |
| 产出 | 只回最后结论 | `content` 只取 `traj.final_answer`，内部步骤仅在 `data` 摘要 | `tools/subagent.py` 返回值 |
| 隔离与传输 | 同进程 / 独立消息 | 同进程、各自独立 `messages` / `Trajectory`；异常打包标准错误 | `tools/subagent.py` `try/except` |

## 3. 调用链

```
main.py / service/app.py / eval/agent_eval.py
        │
        ▼
harness/react.py::run_agent(question, provider, max_steps=8, depth=0)
        │  tools = provider.openai_tools()；depth>=MAX_DEPTH 时剔除 dispatch_subagent
        │  msg, usage = llm_client.chat(messages, tools=tools)
        ▼
modes/function_call/runner.py::FunctionCallProvider.call(name, args)
        │
        ▼
tools/registry.py::dispatch(name, args)
        │  name == "dispatch_subagent" → 强制注入 depth=0，不接受模型传 depth
        ▼
tools/subagent.py::dispatch_subagent(task, role, max_steps, depth)
        │  新建空白 messages；SubagentProvider.openai_tools() → registry.child_specs()
        │  循环最多 max_steps 次：llm_client.chat → registry.dispatch_child
        └─ 只返回最后结论文本，作为 role="tool" 回填父循环
```

## 4. 三个关键工程决定

1. **为什么子代理用独立小循环，而不是直接调 `run_agent`？**
   主循环的 `SYSTEM_PROMPT` 是「医学数据助手」，子代理需要「只回结论、不带主对话」的专门角色；
   独立小循环复用同一个 `llm_client` 和 `Step/Trajectory` 结构，边界更明确，也便于断言上下文空白。
2. **为什么 `depth` 不暴露给模型？**
   `dispatch_subagent` 的 schema 只有 `task / role / max_steps`；`registry.dispatch` 里强制
   `call_args["depth"] = 0`，父循环按 `depth >= MAX_DEPTH` 剔除派发工具。两道防线保证 1 层封顶。
3. **emit 怎么透传到子代理而不改 ToolProvider 协议？**
   `run_agent` 把当前 emit 存在 `harness.react._ACTIVE_EMIT`，子代理通过 `active_emit()` 读取。
   这样三种 provider 的 `call(tool_name, args)` 签名一字不改，前端仍能收到带 `depth` 标记的子代理事件。

## 5. 三种接法的一致性

| 接法 | 派发工具暴露方式 | 文件 |
|---|---|---|
| Function Call | `registry.get_python_schema()` 自动包含第 3 个工具 | `modes/function_call/runner.py` |
| CLI | 白名单加 `dispatch`，`toolcli.py` 加 `dispatch --task ...` 子命令 | `modes/cli/{runner,toolcli}.py` |
| MCP | `@mcp.tool() def dispatch_subagent(...)` 以 JSON 包装结果 | `modes/mcp/server.py` |

MCP 模式下子代理在 MCP server 进程内运行，仍通过 `registry.dispatch_child` 调基础工具；
它不会经由 MCP 协议再次暴露自己，因此深度约束在跨进程场景下同样成立。

## 6. 评测口径与边界

`eval/agent_eval.py` 跑 `with_subagent` / `no_subagent` 两组，6 题（2 多路核查应派发、2 单步检索不该派、
2 拒答题不该派），全部规则判据：派发命中率、误派率、溯源率、拒答正确率、平均步数与耗时。

**已知边界（如实说明）**：
- 并发派发未实现：一次 `tool_calls` 里若模型同时发多个 `dispatch_subagent`，会按序执行，不是并行（对照课件 P20 各家并发上限）。
- 后台通知未实现：当前是同步回收；若要改成「先回已启动 + 完成通知回灌」，需引入任务表与事件队列。
- 子代理产出是自由文本，不做 JSON schema 强校验（对照课件 P21 Hermes 的 `output_schema`）。
- 规则判据只能验证「有没有派、有没有链接、有没有守住拒答」，语义正确性仍需人工看答案。
