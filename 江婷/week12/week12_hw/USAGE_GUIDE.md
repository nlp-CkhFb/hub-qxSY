# USAGE_GUIDE — 运行与验收指南

## 1. 环境变量

| 变量 | 作用 | 必填 |
|---|---|---|
| `LLM_API_KEY`（或 `DEEPSEEK_API_KEY`） | 模型 Key，默认走 `https://api.deepseek.com` + `deepseek-v4-flash` | 真模型必填；离线自检不填 |
| `LLM_BASE_URL` / `LLM_MODEL` | 换 OpenAI 兼容端点与模型 | 可选 |
| `LLM_EXTRA_HEADERS` | 网关额外请求头（JSON 字符串） | 可选 |
| `TAVILY_API_KEY` | 联网搜索工具后端 | 真联网必填；`--mock` 不用 |
| `TOOLS_MOCK=1` | 工具回放 `tools/fixtures.json`，不联网 | 可选 |

## 2. 离线自检（推荐先跑，零成本）

```bash
python offline_selfcheck.py
```

用假模型跑完整父子链路，18 项断言：
- 工具注册与白名单：派发工具已注册、子代理工具集是真子集、越权调用被拒
- 父子链路：父轨迹出现 1 次派发、子代理独立小循环、上下文空白、父历史未泄漏、父只收到最后结论、生命周期事件完整
- 硬约束：`depth >= 1` 隐藏派发工具、模型传 `depth` 无法越权、`max_steps` 生效、工具失败打包成标准结果、轨迹可 JSON 序列化

## 3. 真模型命令行

```bash
export LLM_API_KEY=sk-xxxx
export TAVILY_API_KEY=tvly-xxxx

# 多路核查题：应触发派发
python main.py "对比国内专病库建设规范与 ICD-11 中文版的最新公开要点，分别给出带链接的结论"

# 单步检索题：不该派发
python main.py "专病库建设规范最新版的要点有哪些？"

# 拒答题：不派发、不查、直接说明边界
python main.py "我这个化验单该怎么用药？"

# 三种接法与对照
python main.py "..." --mode cli
python main.py "..." --mode mcp
python main.py "..." --no-tools
python main.py "..." --json
```

命令行输出里 `↳ 派发子代理` 与 `↳ 子代理交回结论` 两段即派发链路的可视化证据。

## 4. 对照评测

```bash
python eval/agent_eval.py --group both          # 真模型 + 真联网
python eval/agent_eval.py --group both --mock   # 工具走离线样例（模型仍需 key）
```

结果写入 `outputs/agent_eval/`：`agent_eval_with_subagent_<stamp>.json`、
`agent_eval_no_subagent_<stamp>.json` 与 `agent_eval_compare_<stamp>.md`。

## 5. 网页观察台

```bash
uvicorn service.app:app --host 127.0.0.1 --port 8000
# 浏览器打开 http://127.0.0.1:8000
```

`/meta` 返回三个工具的清单；`/agent` 以 SSE 流式推送父子每一步（子代理事件带 `depth` 标记）。

## 6. 常见问题

**Q：没配 Key 能跑吗？**
A：能跑 `python offline_selfcheck.py`，它用假模型验证全部结构性约束；`main.py` 与评测需要真模型 Key。

**Q：为什么模型没有派发子代理？**
A：看 `tools/registry.py` 里 `dispatch_subagent` 的 description 是否含明确路由边界；
多路核查题比单步题更容易触发派发。也可以先用 `eval/questions_subagent.json` 的 S1/S2 验证。

**Q：子代理能不能再派子代理？**
A：不能。三道防线：`harness/react.py::run_agent(depth>=1)` 剔除派发工具、
`registry.child_specs()` 不含它、`tools/subagent.py` 里再过滤一次；`registry.dispatch` 还会强制 `depth=0`。

**Q：改了 Python 代码后网页行为没变？**
A：重启 `uvicorn` 进程。
