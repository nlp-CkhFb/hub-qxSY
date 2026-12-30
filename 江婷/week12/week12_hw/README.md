# 第 12 周作业 · 在 harness 中派发 subagent

在 week10「联网搜索 Agent」的最小 harness 上，新增一个 `dispatch_subagent` 工具：
主 agent 可以把独立子任务派给子代理，子代理在**空白上下文 + 工具白名单 + 步数上限**下跑一个小循环，
最后**只把结论交回主 agent**。三种接法（Function Call / CLI / MCP）共用同一套注册与循环。

## 30 秒跑通（不需要 API Key、不联网）

```bash
cd 12开源harness对比/week12_hw
python offline_selfcheck.py
```

假模型跑通父子完整链路，18 项结构性断言：注册与白名单、空白上下文、只回结论、
深度锁死 1 层、步数上限、工具失败隔离、轨迹可序列化。

## 真模型运行

```bash
export LLM_API_KEY=sk-xxxx           # Windows PowerShell: $env:LLM_API_KEY = "sk-xxxx"
export TAVILY_API_KEY=tvly-xxxx      # 联网搜索工具需要；只用 --mock 时可不设

python main.py "对比国内专病库建设规范与 ICD-11 中文版的最新公开要点，分别给出带链接的结论"
python main.py "..." --mode cli
python main.py "..." --mode mcp
python main.py "..." --mock          # 工具回放 tools/fixtures.json，不联网（模型仍需 key）
python eval/agent_eval.py --group both --mock
```

网页观察台：`uvicorn service.app:app --host 127.0.0.1 --port 8000`

## 它演示什么

- **派发是工具调用，不是写死并行**：主 agent 通过 `tool_calls` 决定何时派、派什么任务。
- **六道约束**（课件 P18）：空白上下文 / 同步回收 / 1 层 + 最多 3 步 / 工具白名单真子集 /
  只回最后结论 / 同进程独立 messages + 错误打包。
- **权限只减不增**：`CHILD_TOOLS` 是父工具集去掉 `dispatch_subagent`，子代理天然无法再派。
- **可举证**：`offline_selfcheck.py` 零成本验证机制；`eval/agent_eval.py` 用规则判据做按需派发对照实验。

## 目录

```
week12_hw/
├── main.py                  CLI 入口（打印父子轨迹）
├── offline_selfcheck.py     18 项离线自检（不需要 Key）
├── harness/react.py         ReAct 主循环 + depth 限制 + emit 透传
├── tools/
│   ├── subagent.py          ★ 新增：子代理受限小循环与派发入口
│   ├── registry.py          统一注册 + CHILD_TOOLS 白名单 + dispatch_child
│   └── web_search.py        基础工具（web_search / extract_url）
├── modes/{function_call,cli,mcp}/   三种接法，均暴露派发工具
├── eval/                    6 题评测集 + 两组对照脚本
├── service/                 单页观察台（SSE 流式）
├── common/                  LLM 客户端与轨迹结构
└── 作业报告.md
```

## 从哪读起

1. `tools/subagent.py`：六个设计问题的代码落点
2. `tools/registry.py`：`TOOL_SPECS` / `CHILD_TOOLS` / `dispatch_child`
3. `harness/react.py`：`MAX_DEPTH` 与 `run_agent(depth=...)`
4. `offline_selfcheck.py`：用假模型逐条验收上述约束
