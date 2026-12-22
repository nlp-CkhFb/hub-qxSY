# AI 鸡蛋雷达（week10）——用 websearch 找近期 AI 免费额度

> 沿用 week9「Agent = Model + Harness」的骨架，把工具层换成**真联网的 websearch**，
> 做一个能搜「近期哪些 AI 在发免费额度 / 免费 API / 免费试用」的小雷达。

---

## 一、怎么跑

```bash
cd /d F:\workbuddy\week10\agent

# 不带问题 = 用默认雷达问题
F:\Miniconda3\envs\hf\python.exe main.py

# 带自己的问题
F:\Miniconda3\envs\hf\python.exe main.py "Gemini 最近有免费 API 额度吗？"

# 只要最终 JSON
F:\Miniconda3\envs\hf\python.exe main.py --json
```

或双击/执行 `run.bat "你的问题"`。

- 模型：本机 Qwen2.5-3B-Instruct GGUF（复用 week9 的 `common/llm_client.py` 适配层），不需要 API Key。
- 工具：`web_search`（Bing RSS，**真联网**）+ `fetch_page`（抓网页正文核实）。
- 注意：这个 agent 没有离线 mock 模式。断网时工具会返回「调用失败」并如实写进答案。

---

## 二、目录结构

```
F:\workbuddy\week10\
├── README.md
├── run.bat                  一键运行
└── agent/
    ├── main.py              入口 + WebSearchProvider（Function Calling）
    ├── common/
    │   ├── llm_client.py    本地 GGUF 适配（同 week9，另加 repeat_penalty / max_tokens 768）
    │   └── trajectory.py    轨迹格式（同 week9）
    ├── harness/
    │   └── react.py         ReAct 循环（同 week9，只改了 SYSTEM_PROMPT）
    └── tools/
        ├── messages.py      ok/empty/fail/param 四类消息构造器（同 week9）
        ├── web_search.py    ★ web_search + fetch_page 实现
        └── registry.py      ★ 两个工具的 schema + dispatch
```

结构上仍然是课程的结论：循环和接法不动，只换 Provider 与工具。

---

## 三、实测结果（2026-12-17，RTX 4060 Laptop 8G）

### 3.1 默认问题（近期 AI 免费额度）

```
→ 第 1 步  web_search  {'query': 'AI 免费 API 额度 2026年12月', 'limit': 5}   [OK] 175ms
→ 第 2 步  web_search  {'query': 'AI 免费 API 2026年12月', 'limit': 5}       [OK] 148ms
[答案]
1. 智谱 | 提供免费 API 调用额度 | 到官网注册申请 | https://meetnewai.com/zh/free-tokens 2026-12-16
2. DeepSeek | 免费大模型 API 额度 | 见来源链接 | https://aimap.page/zh-hans/free-models/ 2026-12-17
3. 硅基流动 | 提供免费 API 调用额度 | 到官网注册申请 | https://lmspeed.net/zh/free 2026-12-16
4. 智谱 GLM | 免费大模型 API 额度 | 见来源链接 | https://aimap.page/zh-hans/free-models/ 2026-12-17
活动随时可能变化，请以各平台官方页面为准。
[统计] 2 步 / 失败 0 次 / 42268ms / token {'prompt': 2711, 'completion': 199}
```

搜索结果实际命中了 5 个免费额度汇总站（MeetNewAI、掘金 99 项、jidan.si、yangmao.ai、aitujian 168 项），日期都是 2026-12-16。

---

## 四、踩过的坑（都是实测，别删代码注释）

| 坑 | 实测现象 | 处理 |
|---|---|---|
| 搜索源选择 | DuckDuckGo 超时；百度/搜狗返回 200 但反爬重；cn.bing.com RSS 0.3s 直连、字段干净 | 用 Bing RSS 作为主源 |
| 日期解析 | Bing RSS 在中国区返回 `周三, 16 12月 2026 08:18:00 GMT`，`parsedate_to_datetime` 解析失败 | `_fmt_date()` 加中文日期正则，输出 `2026-12-16` |
| **Bing 中文时间词退化** | 查询带「2026年12月」时结果变成 AI工具集 / IBM / Google AI 等泛站；去掉时间词后结果是免费额度汇总站 | `_strip_time_words()` + 核心词优先、原词补充，双变体合并去重 |
| 3B 复读 | 第一次跑把同一平台重复列 9 遍，撞 1024 token 上限，耗时 90 秒 | `repeat_penalty=1.15`、`frequency_penalty=0.2`、`max_tokens=768`，提示词要求最多 6 条 |
| few-shot 示例带 URL | 模型照抄示例里的 `https://ai.google.dev` 等假链接 | 示例改成占位符，明确「链接必须从搜索结果原样复制」 |
| 3B 只搜一次就总结 | 第一次只搜 1 步，漏掉好结果 | 提示词写死必搜关键词 + 结果内容足够时直接汇总 |
| `fetch_page` 被站点重置 | meetnewai.com 返回 `ConnectionResetError 10054` | 加 `Connection: close` + 重试一次，失败就换链接 |
| Qwen tool_call 花括号残留 | 同 week9：`{{"name":...}}` 解析不出 tool_calls | 复用 week9 的搜索式 `_loads_loose` 修复 |

---

## 五、已知限制（诚实说）

- **3B 的归纳能力有限**：清单只有 4 条且「智谱」与「智谱 GLM」重复；「免费内容」多为笼统的「提供免费 API 调用额度」。
  换更强的模型（7B / 云端 OpenAI 兼容接口，改 `LLM_BACKEND=openai`）会明显变好，代码不用改。
- 搜索结果是「免费额度汇总站」，没有逐个平台官网抓正文——3B 很少主动调用 `fetch_page`。
- Bing 搜索结果会随时间变化，且带时间词的中文查询不稳定（已在工具层清洗）。
- `web_search` 单次约 0.15s；总耗时的主要部分仍是 3B 生成（两次搜索 + 汇总约 40 秒）。

---

## 六、环境变量速查

| 变量 | 默认 | 作用 |
|---|---|---|
| `LLM_LOCAL_GGUF` | Qwen2.5-3B 路径 | 换本地模型 |
| `LLM_N_GPU_LAYERS` | `-1` | GPU 卸载层数；显存不够设 20 或 0 |
| `LLM_N_CTX` | `8192` | 上下文窗口（搜索结果占上下文） |
| `LLM_MAX_TOKENS` | `768` | 单次生成上限 |
| `LLM_REPEAT_PENALTY` | `1.15` | 抑制 3B 复读 |
| `LLM_BACKEND` | `local` | 改 `openai` 可切云端兼容接口 |
