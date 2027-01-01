# week12 作业：在 harness 中派发 subagent

在 week11 的联网搜索 Agent + `research_brief` 技能基础上，加了一个 `dispatch_subagent` 工具：
主 Agent 把「分别调研 A 和 B」类问题拆成两个子任务，**串行**派发给两个子 agent；子 agent 有独立的消息、独立的 backend 和独立技能加载，只把最终简报返回给父 agent；父 agent 汇总后再回答。

```
主 agent (run_agent)
  ├─ dispatch_subagent(task = 调研 RAG)      → 子 agent A（独立上下文）
  │     └─ load research_brief → web_search×2 → fetch_page×2 → 简报
  ├─ dispatch_subagent(task = 调研 AI Agent) → 子 agent B（独立上下文）
  │     └─ load research_brief → web_search×2 → fetch_page×2 → 简报
  └─ 汇总两个简报 → 最终对比
```

## 目录

```
week12/
├── agent.py                    harness：主/子 agent 循环、工具过滤、递归保护
├── llm.py                      离线 mock：对比问题自动拆成两次 dispatch
├── tools.py                    工具 + dispatch_subagent + read_skill_file
├── search.py                   Bing 新闻 RSS 搜索 + 网页正文提取
├── skills/
│   ├── registry.py             索引 / 触发匹配 / 正文加载
│   └── research_brief/         week11 的调研简报技能
├── test_agent.py               离线测试（含派发与递归保护）
├── test_skills.py              技能层测试
├── test_search.py              联网测试
└── README.md
```

## 运行

```bash
# 派发 2 个子 agent，各自做调研简报，父 agent 汇总
python agent.py "分别查一下 RAG 和 AI Agent 的发展趋势，给出对比结论" --save outputs/run.json

# 单任务：不派发，直接走 research_brief
python agent.py "帮我调研一下 RAG 技术的发展趋势，写一份简报"

# 自测
python test_agent.py
python test_skills.py
python test_search.py
```

实测（拆出的子任务会各跑 5 步：2 次搜索 + 2 次抓正文 + 1 次读参考）：

```
[主 agent][skills] 索引 123 tok(est) | 命中 无 | 正文 -
[step 1] dispatch_subagent {"task": "帮我调研一下 RAG 的发展趋势，写一份简报", "max_steps": 8}
          OK  ...  [子 agent] 5 步；技能=['research_brief']；工具=web_search×2、fetch_page×2、read_skill_file×1
[step 2] dispatch_subagent {"task": "帮我调研一下 AI Agent 的发展趋势，写一份简报", "max_steps": 8}
          OK  ...  [子 agent] 5 步；技能=['research_brief']；工具=web_search×2、fetch_page×2、read_skill_file×1

[answer] # 对比：RAG vs AI Agent
...
## RAG
...
## AI Agent
...
[stats] 2 步 / 失败 0 次
```

## 派发机制

- `dispatch_subagent(task, max_steps=8)`：在 `tools.py` 注册；调用时惰性导入 `agent.run_subagent`，避免循环 import。
- 子 agent：`run_agent(..., backend=MockBackend(), allow_subagent=False, depth=1)`，拿到全新的 messages、backend 和工具列表；**看不到父 agent 的对话**。
- 父 agent 只收到工具的 `content`（子 agent 的最终简报 + 一行执行摘要）；子 agent 内部的 `web_search`/`fetch_page` 观察不进入父上下文。
- 子 agent 的内部步骤保存在父步骤的 `data.steps` 里，`--save` 的轨迹 JSON 可以审计：谁派发了什么、子 agent 用了哪些工具、自检是否通过。
- 递归保护有两层：子 agent 的工具 schema 里**没有** `dispatch_subagent`；就算它无视 schema 调用，`run_agent` 在 `allow_subagent=False` 时也会返回 `error_type=not_allowed`。
- 子 agent 的调研会再次触发 `research_brief`：任务文本里带「调研」，所以技能索引/正文机制在子 agent 上同样生效。

## 测试

```
test_agent.py    8/8 通过
  - 常规 6 条（搜索、计算、时间、笔记、抓正文、技能）
  - 对比问题派发 2 个子 agent，两个子 agent 都命中 research_brief 且自检 PASS
  - 假 backend 让子 agent 尝试再派发 → 被 not_allowed 拦截
test_skills.py   全部通过（索引/正文、触发/不触发、注入）
test_search.py   5/5 通过（新闻搜索、直链、抓正文、非法 URL）
```

## 与 week11 的增量

- 新增 `dispatch_subagent` 工具与 `run_subagent()`；
- `agent.py`：按 `allow_subagent` 过滤工具列表，system prompt 动态生成工具清单，增加递归保护和子轨迹记录；
- `llm.py`：主 mock 识别「分别/对比/比较 + A 和 B」自动拆出两个子任务；子 mock 复用原 research_brief 流程；
- 父/子角色在日志与轨迹中区分，子 agent 的步骤嵌在 `data` 里。

## 设计取舍

- **串行派发**：按你确认的方案先串行，接口上随时可以改成并发；子 agent 之间互不共享状态。
- **子任务要自包含**：`dispatch_subagent` 的 `task` 是一句话任务描述，子 agent 没有父对话上下文，所以任务里必须带全要调研的对象。
- **只返回最终结果** + 轨迹留档：父 agent 的上下文不被子 agent 的原始搜索结果占满，需要审计时看 `--save` 的 JSON。
- **mock 仍不是真模型**：子 agent 的「简报」仍是规则拼接的检索材料；真 LLM 接入后，`research_brief` 的步骤、格式和红线会真正约束每个子 agent 的输出。

## 子代理的六个维度（对照 week12 课件）

| 维度 | 本实现的选择 |
|---|---|
| 初始上下文 | 子 agent 只拿 `task` 文本，不继承父对话历史 |
| 生命周期 | `dispatch_subagent` 同步调用，父 agent 串行等待结果 |
| 预算与深度 | 子 agent 有独立 `max_steps`（默认 8）；深度固定 1 层（子 agent 不能再派发）；网络请求自带 15s 超时 |
| 工具与权限 | 子 agent 拿父级全部工具**减去** `dispatch_subagent`，权限只减不增；schema 过滤 + 运行时 `not_allowed` 双重保护 |
| 产出 | 工具 `content` 是最终简报；`data` 是结构化子轨迹（steps / skills / self_check） |
| 隔离与传输 | 同进程隔离：独立 `messages`、独立 `MockBackend`；父子只通过工具返回值传递结果 |

## 与 week12 课程参考实现的关系

课程 `code/multi_agent/` 是一套 **LangGraph 六节点团队**（planner → 年报检索/图谱检索并行 → analyst → writer → reviewer 退回重写），它展示的是「角色分工 + 共享状态 + 图上的边」。

本次作业要求的是 **harness 里派发 subagent**，并且按你确认的选择在 week11 的「单 agent + 技能」harness 上增量，所以实现的是另一种编排方式：

- 参考实现：所有角色共享一份 `TeamState`，由 LangGraph 的边决定下一步；
- 本实现：父 agent 通过 `dispatch_subagent` 工具调用子 agent，子 agent **不共享**父对话，只返回最终简报；子轨迹留档用于审计。

两者都覆盖了 PPT「子代理：六个问题」里的六个维度；本实现的取舍见上表。

## 后续可扩展

- 并行派发：父 agent 一次产出多个 `dispatch_subagent` tool call，harness 用 `ThreadPoolExecutor` 并行执行（当前未实现，保持串行可复现）；
- 子 agent 角色分工：给 `dispatch_subagent` 增加 `tools` / `skill` 参数，限制每个子 agent 能用的工具；
- 子 agent 结果汇总：主 agent 做真正的对比/冲突检查，而不是拼接两份简报；
- 把 week12 课程的 `multi_agent`（state/graph/nodes/run_team）团队模型接入本 harness，作为另一种多 agent 编排方式。
