# week10 作业：联网搜索 Agent

- 单文件 `agent.py`：ReAct 循环 + 工具注册 + 轨迹输出
- 工具：
  - `web_search`：请求 Bing HTML，解析标题、链接、摘要（默认 5 条，最多 10 条）
  - `fetch_url`：抓取 http/https 页面，提取标题和正文前 800 字
  - `calculator`：数学表达式（+ - * / // % **、括号、sqrt/abs/round/min/max）
  - `get_datetime`：当前日期、时间、星期
- 后端：
  - `auto`：有 `LLM_API_KEY` 时走 OpenAI 兼容 API，否则走离线 `RuleLLM`
  - `api`：强制真实模型
  - `mock`：离线规则后端；`web_search` / `fetch_url` 仍执行真实网络请求

## 运行

```bash
pip install requests

# 无 key：RuleLLM 规划工具，搜索/抓取走真实网络
python agent.py "DeepSeek 是什么公司？"
python agent.py "DeepSeek 是什么公司？" --json

# 真实模型：OpenAI 兼容接口
set LLM_API_KEY=sk-xxxx
set LLM_BASE_URL=https://api.deepseek.com
set LLM_MODEL=deepseek-chat
python agent.py --backend api "DeepSeek 是什么公司？"

# 评测：5 条问题，检查工具调用和答案关键词
python eval.py
```

## 示例（mock，真实 Bing 搜索 + 抓取）

```text
[backend] mock
[step 1] web_search {"query": "DeepSeek 是什么公司？", "max_results": 5}
[step 2] fetch_url {"url": "https://www.deepseek.com/"}
[answer] 搜索结果 + 页面正文
[stats] 2 步 / 失败 0 次
```

## 评测结果（本机，5 条）

| id | 问题 | 调用工具 | 结果 |
|---|---|---|---|
| q1 | DeepSeek 是什么公司？ | web_search, fetch_url | pass |
| q2 | DeepSeek V3 是哪家公司发布的？ | web_search, fetch_url | pass |
| q3 | 计算 (12.5 + 7.5) * 3 | calculator | pass |
| q4 | 今天几号？ | get_datetime | pass |
| q5 | 2026年春节是几月几号？ | web_search, fetch_url | pass |

`passed 5/5`；完整记录在 `outputs/eval.json`。

## 文件

- `agent.py`：工具、RuleLLM、API 后端、ReAct 循环、CLI
- `eval.py`：读取 `questions.json`，检查工具调用和关键词
- `questions.json`：5 条评测问题
- `outputs/eval.json`：评测记录
