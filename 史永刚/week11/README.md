# week11 作业：自己做一份 skill，用 harness 加载并使用

这份作业在 week10 的联网搜索 agent 上增量，加了两层：

1. **技能层**：`skills/research_brief/` 是一个可直接复用的 `SKILL.md`（课程 week11 的 frontmatter 格式），带 `references/` 和 `scripts/`；
2. **加载技能**：`skills/registry.py` 实现「索引常驻、正文按需」——索引每轮都进 system prompt，命中触发词时才注入完整正文；`agent.py` 就是加载并执行它的 harness。

skill 选的是 **research_brief（联网调研简报）**：用户要一份带来源的调研简报时，强制多组检索、读正文、标分歧、带 URL，而不是给一段没有出处的回答。

## 目录

```
week11/
├── agent.py                    harness：ReAct 循环 + 技能注入 + 自检
├── llm.py                      离线 mock：命中技能时按 research_brief 步骤规划
├── tools.py                    工具：web_search / fetch_page / calculator / get_datetime / search_notes / read_skill_file
├── search.py                   Bing 新闻 RSS 搜索 + 网页正文提取
├── skills/
│   ├── registry.py             索引 / 触发匹配 / 正文加载 / token 估算
│   └── research_brief/
│       ├── SKILL.md             技能：步骤、输出格式、红线、验收
│       ├── references/source_quality.md   来源分级与核验（用到才读）
│       └── scripts/check_brief.py         自动检查简报
├── test_skills.py              技能层自测（离线）
├── test_agent.py               harness 自测（离线，替换联网工具）
├── test_search.py              联网自测
├── notes.json                  本地课程笔记（沿用 week10）
└── README.md
```

## 运行

```bash
# 命中技能：加载正文 → 两次检索 → 两次抓正文 → 输出简报 → 自检
python agent.py "帮我调研一下 RAG 技术的发展趋势，写一份简报" --save outputs/run.json

# 不命中技能：只注入索引，走普通工具路径
python agent.py "帮我算 12*8"
python agent.py "DeepSeek 最近有什么消息"

# 离线自测
python test_skills.py
python test_agent.py
python test_search.py
```

实测：

```
[skills] 索引 123 tok(est) | 命中 ['research_brief'] | 正文 research_brief=914
[step 1] web_search {"query": "RAG 技术的发展趋势", "count": 5}
[step 2] web_search {"query": "RAG 技术的发展趋势 报告", "count": 5}
[step 3] fetch_page {"url": "https://finance.sina.com.cn/...", "max_chars": 1200}
[step 4] fetch_page {"url": "https://www.cww.net.cn/article?id=603444", "max_chars": 1200}
[step 5] read_skill_file {"skill": "research_brief", "path": "references/source_quality.md"}

[self-check] PASS
```

`self-check` 的内容：

```
PASS  至少 2 组不同检索词（2 组）
PASS  至少 2 次正文抓取（2 次）
PASS  简报含来源 URL（2 条）
PASS  至少 2 个独立域名（finance.sina.com.cn、www.cww.net.cn）
PASS  URL 都来自工具返回（全部可追溯）
PASS  必要小节齐全（ok）
```

## 技能怎么被加载

三层渐进式披露，和课程标准机制一致：

| 层 | 内容 | 什么时候进上下文 | 估算成本 |
|---|---|---|---|
| 索引 | `name + description + when_to_use` | 每轮都进 | 123 tokens |
| 正文 | `SKILL.md` 的步骤/输出格式/红线/验收 | 触发词命中才进 | 914 tokens |
| 参考 | `references/*.md`、`scripts/*.py` | 做到对应步骤才用 `read_skill_file` 读/执行 | 0（未读不进上下文） |

- `trigger` 用 frontmatter 里的 `triggers`（调研、研究、资料、综述、简报、查清楚、了解一下、查资料）做子串匹配，不依赖 LLM；
- `when_to_use` 是写给模型看的人话，`triggers` 是规则匹配的词，两者分开；
- 命中后 `agent.py` 把 `【技能正文：research_brief】` 拼进 system prompt；mock 检测到这段，按技能要求规划：2 组检索词 → 2 个独立来源抓正文 → 用 `read_skill_file` 读 `references/source_quality.md` → 按格式写简报 → 调 `scripts/check_brief.py` 自检。

## 这个 skill 的流程（正文要点）

1. 写清主题、时间范围、对象/地域；
2. 至少 2 组检索词，分别 `web_search`；
3. 从结果里挑 2–3 个来源，至少 2 个独立来源调用 `fetch_page` 读正文；
4. 每条结论标证据等级（已核实 / 单一来源 / 有分歧 / 未证实）；
5. 按固定格式输出：结论摘要、证据表、分歧与未证实、检索词、下一步；
6. 红线：不编 URL/日期/数字，摘要不能当已核实证据，至少 2 个独立域名；
7. 验收：可直接对照清单，或运行 `scripts/check_brief.py`。

## 与 week10 的增量

- 沿用 week10 的 `agent.py` / `llm.py` / `tools.py` / `search.py` / `notes.json`；
- 新增 `skills/` 与技能注入、token 账、`read_skill_file`（按需读 references）、`self_check`；
- 搜索后端从 **Bing 网页抓取** 改为 **Bing 新闻 RSS**（结构化、直链、带日期），因为本周实测网页抓取开始返回无关结果；`web_search` 仍保留网页搜索作为兜底，并加了查询词相关性过滤，过滤掉明显不相关的新闻；
- 新增 `scripts/check_brief.py`，把「至少 2 组检索词 / 2 个来源 / URL 可追溯 / 小节齐全」变成可执行检查。

## 局限（说清楚）

- **模型是离线 mock**：它按规则规划工具，不会像真 LLM 一样归纳正文。所以简报里的「结论摘要」是检索材料的线索，不是真正的语义综合；证据表里的「单一来源（已读正文）」也仅表示读了正文，不代表已交叉核实。接真模型时，技能正文本身会要求它做综合和证据等级判断。
- **搜索是 Bing 新闻 RSS**：适合「最新/趋势/新闻」类调研；对纯学术/冷门主题覆盖有限，且会受搜索引擎限频或结果质量影响。当前实现有相关性过滤，但无法保证 100% 相关。
- **token 数是估算**：本机没有 Qwen tokenizer；课程 harness 用真 tokenizer。接过去时数字会变。
- **没有做课程 week11 的记忆系统**：本次作业只做 skill + 加载；要加 memory 可复用课件 `memory/`，但需要额外设计。

## 放进课程 week11 harness（可选）

把 `skills/research_brief/` 整个拷到 `week11-记忆与技能/code/skills/`，课程注册表就会把它列进 `/skills` 和 `index_block()`，`/agent` 会在触发时把正文注入。注意课程 `skills/test_registry.py` 里断言「扫到 3 个技能」，加进去后要同步改断言；并且课程 harness 需要 `LLM_API_KEY` 才能跑完整对话。

## 自测结果

```
test_skills.py   全部通过（扫描/frontmatter/索引 vs 正文/触发/不触发/注入）
test_agent.py    6/6 通过（含技能 4 步流程 + self_check）
test_search.py   5/5 通过（新闻搜索、web_search、fetch_page、非法 URL）
```
