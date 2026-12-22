# 第 10 周作业 · 联网搜索 Agent（医学数据 / 专病库方向）

> 作业题：**编写一个有联网搜索能力的 agent，其他能力自选。**
> 做法：基于老师 week10 代码的 Agent 框架（ReAct 循环 + 三种接法 + 评测），
> 把工具换成 **Tavily 联网搜索**，主题贴合本人的医学数据 / 专病库工作方向。

---

## 这套代码证明了什么

- 模型知识有截止时间：涉及最新规范 / 政策 / 外部事实，必须联网，不能凭记忆答。
- 「搜索 → 读原文」两步闭环：web_search 拿链接和摘要，extract_url 读原文核对，答案带可核验 URL。
- 用**对照实验**证明联网是必需的：同一批问题，接工具 vs 不接工具，溯源率差多少用数据说话。
- 守住边界：能查资料，但不给诊断 / 用药 / 剂量建议——拒答题照样拒。

---

## 快速开始

### 1. 环境（用课程统一的 conda 环境，系统 python 没有 openai）

```bash
/opt/anaconda3/envs/py312/bin/python -m pip install -r requirements.txt
```

### 2. 配置（只认环境变量，代码里不写死）

```bash
# macOS / Linux
export LLM_API_KEY="sk-xxx"           # 必填，OpenAI 兼容服务
export LLM_MODEL="deepseek-chat"      # 实测用这个；代码默认是 deepseek-v4-flash
export TAVILY_API_KEY="tvly-xxx"      # 必填；不填也能退到 keyless，但共享 IP 易被限流
```

Tavily 免费额度 **1000 次/月、无需信用卡**，注册即领：`https://app.tavily.com`。

### 3. 命令行跑一题

```bash
/opt/anaconda3/envs/py312/bin/python main.py "专病库建设规范最新版的要点有哪些？"
/opt/anaconda3/envs/py312/bin/python main.py "..." --mode cli      # 换 CLI 接法
/opt/anaconda3/envs/py312/bin/python main.py "..." --mode mcp      # 换 MCP 接法
/opt/anaconda3/envs/py312/bin/python main.py "..." --no-tools      # 对照组
```

### 4. 网页观察台（可选，现场演示很直观）

```bash
/opt/anaconda3/envs/py312/bin/python -m uvicorn service.app:app --host 127.0.0.1 --port 8000
# 浏览器打开 http://127.0.0.1:8000，可勾选「对照组模式」现场对比
```

### 5. 跑评测（接工具 vs 不接工具）

```bash
export LLM_API_KEY=... TAVILY_API_KEY=...
/opt/anaconda3/envs/py312/bin/python eval/agent_eval.py --group both
# 报告：outputs/agent_eval/agent_eval_compare_<时间戳>.md
```

---

## 我写了什么（个人贡献）

| 文件 | 作用 |
|---|---|
| `tools/web_search.py` | **核心**：Tavily 搜索 + 提取，结构化返回，429 / 空结果 / 超时三态分开 |
| `tools/registry.py` | 改为只注册 web_search / extract_url，description 写明路由边界 |
| `harness/react.py` | SYSTEM_PROMPT 从投研改成医学数据助手，加联网与溯源约束 |
| `eval/questions_web.json` | 自建 7 题（时效 / 事实 / 拒答），围绕专病库方向 |
| `eval/agent_eval.py` | 对照评测：工具调用率 / 溯源率 / 拒答正确率，纯规则判分 |
| `service/app.py` + `static/index.html` | 网页观察台改成联网工具演示，带对照组开关 |
| `modes/{function_call,cli,mcp}` | 三种接法同步换成本周工具 |

老师原课件里的年报知识层（knowledge/、旧评测、投研工具）与本作业主题无关，
已从提交版中剔除，不参与运行（工作目录保留 `_unused_原课件/` 供对照）。

---

## 两个工具

| 工具 | 覆盖 | 不覆盖 |
|---|---|---|
| `web_search` | 最新规范 / 政策 / 外部事实 / 概念出处 | 已有链接读全文 → 用 extract_url；诊疗建议 → 超出能力 |
| `extract_url` | 按链接读原文、核对数字与表述 | 还没链接 → 先 web_search |

工具描述是**给模型看的路由信号**：每个都点名「什么时候别用我、去用另一个」。

---

## 已知限制（如实说明）

- keyless 免注册模式共享 IP 易被限流（429）；正式演示请配免费 key。
- Tavily 返回的是网页摘要，可能不准或过时；关键结论要靠 extract_url 读原文，模型在冒烟测试中已能做到「读不到正文就如实说无法核实」。
- 评测的语义正确性靠人工看报告里的答案判断，规则指标只判「调没调工具 / 有没有链接 / 拒没拒答」。
- 不及格项不会硬答：命中限流或查不到时，工具返回结构化失败，模型如实告知用户。
