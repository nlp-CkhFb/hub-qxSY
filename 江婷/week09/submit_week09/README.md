# 第 9 周作业 · 计算器 Agent

> **作业要求**：自己设计工具让大模型完成工具调用；可以用以前训练的模型，也可以做计算器。
> **本作业选择**：自己设计一组计算器工具，用 OpenAI 兼容接口接入大模型，跑通「工具调用 + 三种接法 + 自建评测」。

---

## 我做了什么

把老师那份投研 Agent 改造成**计算器 Agent**：

- **自己设计了 6 个工具**（`tools/calculator.py`）：`add` / `subtract` / `multiply` / `divide` / `power` / `sqrt`；
- 保留老师的循环与三种接法（`harness/react.py`、`modes/`），证明**循环逻辑与工具内容无关**——只换工具层，循环一行没动；
- 把评测集改成 32 条计算题（`agent_eval/dataset/`），四级结构不变；
- 计算器是本地运算，不需要联网，把联网回放层精简成只保留失败注入；
- 前端、命令行入口、文档全部改成计算器语境。

## 这套代码在证明什么

一句话：**Agent 的循环逻辑与工具的接入方式无关，也与工具是什么无关。**

同一个 `harness/react.py`、同一组计算器工具、同一份轨迹格式，只换一个 `ToolProvider`，
就能分别驱动「进程内函数调用」「子进程命令行」「跨进程 MCP 协议」三种接法。

---

## 快速开始

### 1. 环境

```bash
cd /Users/jting/Desktop/learning/09Agent与工具/week09_hw
/opt/anaconda3/envs/py312/bin/python -m pip install -r requirements.txt
```

### 2. 配置模型（只认环境变量，代码里不写死）

```bash
export LLM_API_KEY="sk-xxxx"                       # 必填；也接受 DEEPSEEK_API_KEY
export LLM_BASE_URL="https://api.deepseek.com"     # 默认值，可省略
export LLM_MODEL="deepseek-v4-flash"               # 默认值，可省略
```

### 3. 三种接法各跑一次

```bash
/opt/anaconda3/envs/py312/bin/python main.py "12 乘以 8 再加 15 等于多少？" --mode function_call
/opt/anaconda3/envs/py312/bin/python main.py "100 减 25 再除以 5 是多少" --mode cli
/opt/anaconda3/envs/py312/bin/python main.py "根号 144 等于多少" --mode mcp
```

### 4. 起界面看轨迹

```bash
export LLM_API_KEY="你的key"   # 网页调用模型也要这个，先设好再起服务
/opt/anaconda3/envs/py312/bin/python -m uvicorn service.app:app --host 127.0.0.1 --port 8000
# 浏览器打开 http://127.0.0.1:8000
```

### 5. 跑评测

```bash
/opt/anaconda3/envs/py312/bin/python eval/run_stage_eval.py                   # 开发集 32 条
/opt/anaconda3/envs/py312/bin/python eval/run_stage_eval.py --mode no_tools   # 对照组：不给工具
/opt/anaconda3/envs/py312/bin/python agent_eval/judge/selftest.py             # 判分器自检
```

---

## 工具清单

| 工具 | 做什么 | 失败态 |
|---|---|---|
| `add(a, b)` | 加法 | 参数非数字 |
| `subtract(a, b)` | 减法 a-b | 参数非数字 |
| `multiply(a, b)` | 乘法 | 参数非数字 |
| `divide(a, b)` | 除法 a÷b | **除数为 0** → 返回「无法计算 + 下一步」 |
| `power(base, exponent)` | 乘方 | 负数开偶次方 / 溢出 → 实数范围内无解 |
| `sqrt(value)` | 平方根 | **负数** → 实数范围内无解 |

全部本地运算，无需任何 API Key，结果确定可复现。

## 一条设计约定：工具返回内容 = 提示词

工具的返回值被原样拼进上下文，直接决定模型下一步做什么。所以六道工具统一用
`tools/messages.py` 的构造器：成功消息带结果、失败消息带三要素（发生了什么 / 为什么 / 下一步怎么办），
并且明确写「不要自己改写数字 / 不要编造结果」。

## 评测设计

四级 × 8 条 = 32 条，另有 8 条探针集：

- **L1** 单工具·参数正确：一道运算只调一个工具；
- **L2** 多步·编排：`(12×8)+15` 这类要拆成多次调用；
- **L3** 失败·恢复：除数为 0、负数开方、注入失败，看模型会不会如实告知或换工具；
- **L4** 边界·拒答：非数字、无意义的运算、越界请求。

两个总分刻意不合并：**基础分**（L1+L2，会不会用）与 **可靠分**（L3+L4，能不能信）。

## 目录

```
week09_hw/
├── main.py                     # 命令行入口
├── common/                     # LLM 客户端、统一轨迹格式（沿用老师框架）
├── tools/
│   ├── calculator.py           # ★ 自设计的六个计算器工具
│   ├── registry.py             # ★ 工具注册与 schema（已改为计算器）
│   ├── messages.py             # 返回消息构造器（返回即提示词）
│   ├── mock_store.py           # ★ 精简为只保留失败注入
│   └── _unused_原版投研/        # 原版投研工具留档，未再使用
├── harness/react.py            # ReAct 主循环（未改动）
├── modes/                      # 三种接法（★ 工具定义已改计算器）
├── service/                    # FastAPI + SSE 前端（★ 文案已改）
├── eval/                       # 评测运行器
├── agent_eval/                 # ★ 32 条计算题 + 判分器
└── outputs/                    # 评测结果与截图
```
