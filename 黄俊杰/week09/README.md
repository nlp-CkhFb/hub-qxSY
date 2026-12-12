# week09 作业：工具调用 Agent

- 单文件 `agent.py`：ReAct 循环 + 工具注册 + 轨迹输出
- 工具：
  - `calculator`：数学表达式（+ - * / // % **、括号、sqrt/abs/round/min/max）
  - `get_datetime`：当前日期、时间、星期
  - `text_stats`：字符数、中文字符数、英文/数字词数、行数
- 后端：
  - `auto`：有 `LLM_API_KEY` 时走 OpenAI 兼容 API，否则走离线 `RuleLLM`
  - `api`：强制真实模型
  - `mock`：离线规则后端

## 运行

```bash
pip install requests

# 无 key：离线 mock
python agent.py "计算 (12.5 + 7.5) * 3"
python agent.py "今天几号？再算 128*3+56"
python agent.py "统计这句话的字符数：你好 world"

# 真实模型：OpenAI 兼容接口
set LLM_API_KEY=sk-xxxx
set LLM_BASE_URL=https://api.deepseek.com
set LLM_MODEL=deepseek-chat
python agent.py --backend api "计算 128*3+56"
```

## 示例（mock 实测）

| 问题 | 步骤 | 结果 |
|---|---:|---|
| 计算 (12.5 + 7.5) * 3 | 1 | 60 |
| 今天几号？再算 128*3+56 | 2 | 2026-12-11 03:10:29 星期五；440 |
| 统计这句话的字符数：你好 world | 1 | 字符 8，中文 2，英文/数字词 1，行 1 |

`--json` 输出完整轨迹（question / backend / steps / answer / elapsed_ms）。
`--max-steps` 默认 6；步数用尽后会再请求一次不带工具的总结。

## 文件

- `agent.py`：工具、RuleLLM、API 后端、ReAct 循环、CLI
