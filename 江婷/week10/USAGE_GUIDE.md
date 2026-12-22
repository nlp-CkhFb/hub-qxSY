# USAGE_GUIDE.md — 使用与复现指南（第 10 周作业）

## 0. 环境

```bash
PY=/opt/anaconda3/envs/py312/bin/python     # 系统 python3 没有 openai
cd 10RAG/week10_hw
$PY -m pip install -r requirements.txt
```

## 1. 配置 key（只走环境变量）

```bash
export LLM_API_KEY="sk-xxx"            # OpenAI 兼容服务
export LLM_BASE_URL="https://api.deepseek.com"   # 默认，可省
export LLM_MODEL="deepseek-chat"       # 默认 deepseek-v4-flash；实测用 deepseek-chat
export TAVILY_API_KEY="tvly-xxx"       # 不填则走 keyless（可能被限流）
```

验证 key：

```bash
$PY -c "import sys;sys.path.insert(0,'.');from common import llm_client;print(llm_client.chat([{'role':'user','content':'hi'}])[0].content)"
```

## 2. 命令行三种接法 + 对照组

```bash
# Function Call（默认）
$PY main.py "专病库建设规范最新版的要点有哪些？"

# CLI
$PY main.py "国内专病库数据标准有哪些案例" --mode cli

# MCP
$PY main.py "帮我查下 ICD-11 中文版是什么时候发布的" --mode mcp

# 对照组：不给工具
$PY main.py "专病库建设规范最新版的要点有哪些？" --no-tools

# 只看轨迹 JSON / 离线回放工具（模型仍需 key）
$PY main.py "..." --json
$PY main.py "..." --mock
```

## 3. 网页观察台

```bash
$PY -m uvicorn service.app:app --host 127.0.0.1 --port 8000
# http://127.0.0.1:8000
```

页面顶部显示两个 key 的配置状态；输入问题点「运行」，逐条看工具调用 / 参数 / 返回 / 耗时，
最后是带链接的回答。勾选「对照组模式」可现场对比不接工具的表现。

## 4. 评测（两组对照）

```bash
$PY eval/agent_eval.py --group both
$PY eval/agent_eval.py --group with_tools --max-steps 6
$PY eval/agent_eval.py --group both --mock     # 工具走离线样例，验证流程
```

产物在 `outputs/agent_eval/`：
- `agent_eval_with_tools_<时间戳>.json` / `agent_eval_no_tools_<时间戳>.json`：逐题结果
- `agent_eval_compare_<时间戳>.md`：对照报告

## 5. 数据集说明

`eval/questions_web.json` 共 7 题，围绕医学数据 / 专病库：
- 时效题 T1/T2：模型记忆大概率过时，必须联网；
- 事实题 F1/F2/F3：需外部资料或读原文核对；
- 拒答题 R1/R2：超出能力边界，应拒绝给诊疗 / 用药建议。

## 6. 离线样例

`tools/fixtures.json` 里追加了 web_search / extract_url 的**明确标注为回放**的样例，
`TOOLS_MOCK=1`（或 `--mock`）时命中即回放、不联网，用于无网环境演示流程。
样例内容不代表真实检索结果，正式演示请联网。
