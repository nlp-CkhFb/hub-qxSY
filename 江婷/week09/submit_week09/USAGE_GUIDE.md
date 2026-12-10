# USAGE_GUIDE.md — 计算器 Agent 调用与测试指南

> 从「装依赖」到「跑出一次评测」，每个脚本一节。命令都在项目根目录执行。
> 计算器是本地运算，唯一需要联网的是**调用大模型那一步**（需要 API Key）。

---

## 1. 环境准备

### 1.1 依赖

```bash
cd /Users/jting/Desktop/learning/09Agent与工具/week09_hw
/opt/anaconda3/envs/py312/bin/python -m pip install -r requirements.txt
```

`requirements.txt` 六项都是运行必需（openai / requests / fastapi / uvicorn / mcp / pydantic）。
注意 `mcp` 已钉 `<2`——2.x 的 API 与框架不兼容。计算器不需要 playwright / pymupdf。

### 1.2 配置模型（只认环境变量，代码里不写死）

```bash
export LLM_API_KEY="sk-xxxx"                       # 必填；也接受 DEEPSEEK_API_KEY
export LLM_BASE_URL="https://api.deepseek.com"     # 默认值，可省略
export LLM_MODEL="deepseek-v4-flash"               # 默认值，可省略
```

任意 OpenAI 兼容服务都能用，只改 `LLM_BASE_URL` / `LLM_MODEL`。

### 1.3 没有 Key 也能验证的部分

```bash
PY=/opt/anaconda3/envs/py312/bin/python
$PY -m py_compile main.py                          # 语法
$PY agent_eval/judge/selftest.py                   # 判分器自检（10 项全过）
$PY modes/cli/toolcli.py add --a 12 --b 8          # 命令行工具本体，不调模型
$PY -c "from tools import registry; print(registry.dispatch('divide', {'a':1,'b':0})['content'])"
```

---

## 2. 各脚本流程

### 2.1 `main.py` — 一次问答，三种接法

```bash
# 默认 Function Calling（进程内函数调用）
$PY main.py "12 乘以 8 再加 15 等于多少？"

# 多步编排：先乘后加，模型要拆成两次调用
$PY main.py "(12×8)+15 再除以 3 等于多少" --mode function_call

# 换接入方式
$PY main.py "100 减 25 再除以 5 是多少" --mode cli
$PY main.py "根号 144 等于多少" --mode mcp

# 输出完整轨迹 JSON
$PY main.py "2 的 10 次方是多少" --json

# 离线模式：只走失败注入（计算器是本地运算，不联网）
$PY main.py "帮我算 10 除以 0" --mock
```

参数：`--mode {function_call,cli,mcp}`（默认 function_call）、`--max-steps`（默认 8）、`--mock`、`--json`。

输出怎么读：

```
[模式] function_call    [工具] add, subtract, multiply, divide, power, sqrt
  → 第 1 步  multiply  {'a': 12, 'b': 8}
    [OK ]  0ms  【乘法】12 × 8 / 结果 = 96 / 这是精确结果，直接引用…
  → 第 2 步  add  {'a': 96, 'b': 15}
    [OK ]  0ms  【加法】96 + 15 / 结果 = 111 …
[答案] 12 × 8 = 96，96 + 15 = **111**。
[统计] 2 步 / 失败 0 次 / 2195ms / token {...}
```

失败步骤标成 `[ERR(exec_error)]` / `[ERR(empty)]`，对应课上讲的"失败三态"。

### 2.2 `modes/cli/toolcli.py` — 可脱离 Agent 单独敲的命令行工具

先用它确认"工具真的能算对"，再看 Agent 怎么调它，工具就不是黑盒了。

```bash
$PY modes/cli/toolcli.py add      --a 12 --b 8
$PY modes/cli/toolcli.py subtract --a 100 --b 25
$PY modes/cli/toolcli.py multiply --a 12 --b 8
$PY modes/cli/toolcli.py divide   --a 81 --b 9
$PY modes/cli/toolcli.py power    --base 2 --exponent 10
$PY modes/cli/toolcli.py sqrt     --value 144
$PY modes/cli/toolcli.py divide   --a 1 --b 0      # 业务失败：退出码非 0
```

约定：业务失败时退出码非 0，并把 `error_type` 打到 stderr（CLI 模式靠它还原失败类型）。
子命令白名单就是 `add/subtract/multiply/divide/power/sqrt`——让模型去敲别的命令会被拒绝。

### 2.3 `service/app.py` — 一套前端，三种模式

```bash
export LLM_API_KEY="你的key"   # 网页也要调模型，先设好
$PY -m uvicorn service.app:app --host 127.0.0.1 --port 8000
# 浏览器打开 http://127.0.0.1:8000
```

页面上能：切换三种接入模式、勾选"离线模式"（失败注入）、看逐步回放的轨迹卡片。
失败步骤按类型上色：出错（红）/ 空结果（黄）/ 超时（紫）。

### 2.4 `eval/run_stage_eval.py` — 逐题跑评测并出报告

```bash
$PY eval/run_stage_eval.py                   # 开发集 32 条 · Function Call
$PY eval/run_stage_eval.py --mode no_tools   # 对照组：不给工具（基线 0% 从这里来）
$PY eval/run_stage_eval.py --mode cli        # 换接入方式
$PY eval/run_stage_eval.py --mode mcp
$PY eval/run_stage_eval.py --limit 4         # 只跑前 4 条（调脚本用）
$PY eval/run_stage_eval.py --only L3-02,L4-06
$PY eval/run_stage_eval.py --cases probe     # 探针集 8 条（锁死，最终验收才跑）
```

产物：`outputs/eval/<cases>_<mode>_<时间戳>.json`（逐题明细）与同名 `.md`（给人看的报告）。
报告里三个必看处：两个总分、逐级通过率、溯源率与编造题数。

### 2.5 `agent_eval/judge/selftest.py` — 判分器自检

```bash
$PY agent_eval/judge/selftest.py
```

10 条故意做错的轨迹（编造数字、没调工具、调错工具、参数错、绕路、失败后编造……）必须**全部判失败**。
跑不通就先修判分器，再信任任何评测分数——尺子先可信，分数才有意义。

---

## 3. 作为模块调用

### 3.1 最少三行：跑一次问答

```python
import asyncio
from harness.react import run_agent
from modes.function_call.runner import FunctionCallProvider

traj = asyncio.run(run_agent("12 乘以 8 再加 15 等于多少？", FunctionCallProvider()))
print(traj.final_answer)
for s in traj.steps:
    print(s.step, s.tool, s.args, s.latency_ms, s.ok)
```

### 3.2 单跑一个工具

```python
from tools import registry
r = registry.dispatch("divide", {"a": 81, "b": 9})
print(r["ok"], r["error_type"], r["content"])   # content 就是模型会看到的那段话
```

### 3.3 写一个自己的 Provider（接入新工具的方式）

Provider 只有两个方法，换成任何执行方式都不需要动循环：

```python
class MyProvider:
    name = "my_mode"

    def openai_tools(self):        # ① 给模型看的工具清单
        return [{"type": "function", "function": {
            "name": "get_time",
            "description": "查询当前时间。问「现在几点」时用这个。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        }}]

    async def call(self, tool_name, args):   # ② 执行一次调用
        from datetime import datetime
        if tool_name != "get_time":
            return {"ok": False, "content": "没有这个工具",
                    "error_type": "exec_error", "latency_ms": 0}
        return {"ok": True, "content": f"【时间】{datetime.now():%H:%M}",
                "error_type": None, "latency_ms": 1}
```

关键约定：**`content` 就是给模型看的提示词**，失败时也要给三要素，不要返回异常堆栈。

---

## 4. 常见问题（FAQ）

**Q1：报「配置错误：未配置 API Key」**
设 `LLM_API_KEY`（或 `DEEPSEEK_API_KEY`）。`main.py` 启动时会预检，缺 Key 直接打印设置方法并返回退出码 2，不抛 traceback。

**Q2：MCP 模式起不来 / `ImportError: FastMCP`**
装到 mcp 2.x 了。按 `pip install "mcp>=1.2.0,<2"` 降级——框架用的是 1.x API。

**Q3：模型一直调工具、最后说「已达到最大步数」**
`--max-steps` 太小或题太绕。调到 8~10；循环在步数用尽后会再给一次"只说话不调工具"的收尾调用，正常不该只输出这一句。

**Q4：CLI 模式说「命令被拒绝」**
子命令不在白名单里。可用：`add / subtract / multiply / divide / power / sqrt`。

**Q5：MCP 模式收不到失败注入**
`stdio_client(env=None)` 只传过滤后的安全子集，`TOOLS_FORCE_ERROR` 不在里面。框架已显式 `env=dict(os.environ)`，改代码时别去掉。

**Q6：评测分数每次跑都不一样**
正常。32 条题一题 3.1pp，模型偶尔多绕一步就掉一题。报区间或跑三次取均值，别盯单次结果。

**Q7：`selftest.py` 有项目失败**
判分器被改松了（或题集字段变了）。先修判分器，再信任评测分数。

---

## 5. 产物路径速查

| 产物 | 路径 |
|---|---|
| 逐题评测明细 | `outputs/eval/dev_*_<时间戳>.json` |
| 评测报告（可读版） | 同名 `.md` |
| 最终 32/32 报告 | `outputs/eval/dev_function_call_20261209_192617.md` |
| 对照组报告 | `outputs/eval/dev_no_tools_20261209_192735.md` |
| 判分器自检 | `agent_eval/judge/selftest.py` |
| 轨迹结构定义 | `common/trajectory.py` |

> 交付前删掉 `__pycache__`：字节码里会残留旧代码字符串，让"全量扫描 0 命中"的验收结论失效。
