# 本地可运行 Agent：大模型 + Harness（week9 课程方法落地）

> 依据 `D:\CK\study\八斗\课程\week9-Agent与工具\week9-Agent与工具` 全部材料（PPTX 52 页 + code 全目录）实现。
> 核心命题：**Agent = Model + Harness**。模型负责决定，harness 负责把决定变成动作、把结果回填、把循环收住。
> 本项目把课程原本调用云端 DeepSeek 的那一层，换成了**本机 GGUF 模型**；harness 循环、工具层、轨迹格式一行未改。

---

## 一、最终成果（先说结论）

| 项 | 结果 |
|---|---|
| 模型 | Qwen2.5-3B-Instruct-Q4_K_M（1.96 GB），本地 llama.cpp 推理，GPU 全卸载 |
| 接入方式 | Function Calling（进程内函数调用，课程里 31–32/32 的最稳接法） |
| 工具 | 6 个（行情 / K线 / 新闻 / 公司简介 / 汇率 / 公告），22 条离线录制样例 |
| 循环 | 课程原版 `harness/react.py`：整条回填 → 逐条执行 → 结果回填 → 空 tool_calls 收尾 → 步数用尽强制收尾 |
| 实测（茅台现价换算美元） | **2 步 / 0 失败 / 20.1 秒**，答案自动带参考汇率说明，与课程演示轨迹同形 |
| API Key / 联网 | 都不需要（工具走离线样例，模型在本机） |

---

## 二、模型选型：实测过程与结论（不粉饰）

### 2.1 先找现成的：`F:\huggingface_cache\models`

目录里唯一的 LLM 是 `Ternary-Bonsai-2-27B-Q2_0.gguf`（7.2 GB，三值量化）。
实测结论——**不能用作本项目的 agent 模型**，两个独立原因：

1. **量化类型非常规**：`gguf` 库读元数据直接报
   `ValueError: np.uint32(42) is not a valid GGMLQuantizationType`。
   llama.cpp 运行库虽能加载，但属于未受良好支持的自定义类型。
2. **工具调用不可用且太慢**：CPU 加载后实测生成 63 token 用了 **65.6 秒**；
   模型输出的 `<tool_call><function=get_stock_quote>...` 是自定义文本格式，
   llama.cpp 解析不出结构化 `tool_calls`。agent 一次问答要 3 轮模型调用，
   按这个速度单题要 3 分钟以上，不满足「不白等」。

### 2.2 下载新模型

镜像 `https://hf-mirror.com` 可直连（huggingface.co 超时），从
`Qwen/Qwen2.5-3B-Instruct-GGUF` 下载 `qwen2.5-3b-instruct-q4_k_m.gguf`，

保存位置：`F:\huggingface_cache\models\Qwen2.5-3B-Instruct-GGUF\qwen2.5-3b-instruct-q4_k_m.gguf`

选型理由：3B 足够小（显存还剩 ~5 GB，全卸载安全）、中文可用、
官方 GGUF 带 tool 模板；4 秒一轮模型推理，3 轮问答约 20 秒，可接受。
磁盘 F 盘尚有 319 GB 空闲，空间不是约束。

### 2.3 一个必须知道的适配坑（已写进代码注释）

Qwen2.5-3B 官方 GGUF + llama.cpp 0.3.38 的实际行为：

- 传 `tools=[...]` 后模型**确实输出了正确的工具名和参数**；
- 但包在 `<tool_call>...</tool_call>` 文本里，`message.tool_calls` 是空的；
- 而且 Jinja 转义残留的**花括号层数不稳定**，同一条命令多次运行会看到三种写法：

| 形态 | 例子 | 说明 |
|---|---|---|
| A | `{{"name": ..., "arguments": {"symbol": "茅台"}}` | 仅开头多一个 `{` |
| B | `{{"name": ..., "arguments": {{"symbol": "600519"}}}}` | 内外都是双括号 |
| C | `{"name": ..., "arguments": {...}}` | 干净 JSON |

我第一版只写「剥一层」——被 A 逃掉了（剥完仍非法）；
第二版写「统一折叠 `{{}}`」——又把 A 结尾 arguments 的 `}` 一起吃掉，还是失败。
最终改成**搜索式修复**：对候选字符串做广度优先搜索，每步允许「删开头 `{`」
「删结尾 `}`」「折叠 `{{ }}`」，深度上限 3。候选最多几十个，开销可忽略。

这一层层踩过来的过程，正是课程第 9 讲说的「手写 Prompt 解析版 vs 原生 tool_calls」
两种封装的现实版：**原生字段优先，文本解析兜底**，`harness/react.py` 一行都不用改。
另外补了一个 stderr 诊断：模型明确输出了 `<tool_call>` 却解析失败时会打印警告，
避免以后换模型时**静默退化**成普通问答（这种问题最难查）。

### 2.4 3B 小模型的真实短板（实测，别当成 bug）

工具调用链路修好后，模型选什么工具、传什么参数仍受模型能力限制。实测同一批问题：

| 提问 | 模型行为 | 结果 |
|---|---|---|
| `600519 现价换算成美元` | 行情 → 换算，参数准确 | **2 步 / 0 失败**（推荐这样问） |
| `贵州茅台现价换算成美元是多少` | 先换算 1 元，再传 `600519.SH` | 顺序颠倒 + 后缀没归一，失败 |
| `茅台现在多少钱` | 传 `symbol="茅台"` | 离线样例库没有该键，查不到 |

结论：**尽量直接给 6 位代码**。这是 3B 与课程所用 DeepSeek（31/32）的真实差距，
不是 harness 的问题——把模型换成 7B/云端模型，同一套代码不用改。

---

## 三、运行方式

### 3.1 一键运行（推荐）

```bat
F:\workbuddy\week9-agent-local\run_agent.bat "600519 现价换算成美元"
F:\workbuddy\week9-agent-local\run_agent.bat "贵州茅台最近有什么新闻" function_call 8
```

脚本会设置 `TOOLS_MOCK=1`（离线样例）和 `LLM_BACKEND=local`（本地模型）。

> 提问时尽量用 6 位代码（如 `600519`），3B 模型传简称/带后缀代码不稳定，原因见 2.4。

### 3.2 手动运行（直接用 agent 文件夹里的代码）

```bash
cd F:\workbuddy\week9-agent-local\agent
set TOOLS_MOCK=1
set LLM_BACKEND=local
F:\Miniconda3\envs\hf\python.exe main.py "600519 现价换算成美元" --mode function_call --max-steps 8 --mock
```

PowerShell 用 `$env:TOOLS_MOCK="1"`，Git Bash 用 `export TOOLS_MOCK=1`。
完整说明（全部参数、环境变量、显存调优、退出码）都写在 `agent/main.py` 顶部的注释里。

### 3.3 不用改代码就能切的设置（环境变量）

| 变量 | 默认 | 作用 |
|---|---|---|
| `LLM_BACKEND` | `local` | `local`=本机 GGUF；`openai`=课程原版云端接口 |
| `LLM_LOCAL_GGUF` | 上面 3B 路径 | 换模型 |
| `LLM_N_GPU_LAYERS` | `-1` | GPU 卸载层数；显存紧张改 20 或 0（纯 CPU） |
| `LLM_N_CTX` | `8192` | 上下文窗口 |
| `LLM_MAX_TOKENS` | `1024` | 单次生成上限 |
| `TOOLS_MOCK` | 空 | `1`=离线回放，不联网 |
| `MESSAGE_STYLE` | `full` | `terse/plain/full`，工具错误消息三档措辞 |

---

## 四、代码结构与「薄壳」实证

```
F:\workbuddy\week9-agent-local\
├── README.md                 本文件
├── run_agent.bat             一键运行（可选，直接用 agent/ 里的代码也行）
├── notes/                    ★ 不参与运行：实验记录 + 排查工具（详见 notes/README.md）
│   ├── README.md             说明每个探针脚本什么时候用
│   ├── pptx_extract.txt      课程 52 页全文
│   ├── extract_pptx.py       提取 PPTX 的脚本
│   ├── inspect_gguf.py       27B 元数据检查（量化类型报错证据）
│   ├── probe_tools.py        27B 工具调用探针（失败证据）
│   ├── probe_qwen.py         3B 工具调用探针（成功验证）
│   ├── smoke_tools.py        离线工具层自检（不需要模型）
│   ├── debug_raw.py          打印模型原始输出（排查 tool_call 解析用）
│   └── download_model.py     从 hf-mirror 下载 GGUF
└── agent/                    ★ 真正运行的代码：从课程 code 复制，只改 LLM 层
    ├── main.py               入口（顶部有完整使用说明；改了本地模式提示）
    ├── common/
    │   ├── llm_client.py     ★ 唯一大改：本地 llama.cpp 后端 + tool_call 形状适配
    │   └── trajectory.py     轨迹格式（未改）
    ├── tools/                6 个工具 + 消息构造器 + 22 条样例（未改）
    ├── harness/react.py      ReAct 循环（未改，一行都没动）
    └── modes/                三种接法（FC 已验证，CLI/MCP 代码随课程保留）
```

一句话区分：**`agent/` 是产品，`notes/` 是实验室记录**。
删掉 `notes/` 和 `run_agent.bat`，`agent/` 依然能独立运行。

这正是课程最核心的结构性结论：**接入方式是一层薄壳**。
换模型只改 `common/llm_client.py`（给模型换了个「从哪来」），
harness 循环、Provider 协议、工具实现、轨迹格式、前端/评测（若接上）全部复用。

---

## 五、课程方法的落地对照

| 课程要点 | 本项目对应 |
|---|---|
| Agent = Model + Harness | Model = 本机 Qwen2.5-3B；Harness = react.py + tools/ |
| 循环四步：想→做→看→再问 | `run_agent()` while 循环，`tool_calls` 空即收尾 |
| 一条消息多个 tool_calls 要整条回填 | react.py 原版实现（已保留） |
| 步数用尽给一次「只准说话」收尾 | `_forced_summary()`（已保留） |
| 返回值就是提示词 | 四个消息构造器 ok/empty/fail/param（已保留） |
| 失败三态 empty/exec_error/timeout | 工具层已实现，见 smoke_tools.py 实测 |
| 三种接法 FC/CLI/MCP | FC 已端到端跑通；CLI/MCP 代码随课程复制保留 |

---

## 六、已知限制与后续

- 3B 模型在复杂题上工具选择稳定性弱于课程用的 DeepSeek（课程 31/32，本项目未跑完整 32 条评测集）。
  具体表现见 2.4：简称不归一、会给代码加 `.SH` 后缀、多步题偶尔顺序颠倒。**问 6 位代码最稳**。
- 离线样例库只覆盖 8 个标的（000858、002415、300750、600519、601318、sh000001、sh999999、贵州茅台），
  问其它标的会返回「样例库里没有」——这是课程 mock 机制的设计，不是 bug，联网即可。
- 模型采样并非严格确定：同一条命令两次运行，工具调用文本的花括号层数可能不同（见 2.3），
  解析层已覆盖已知变体；若出现新变体，stderr 会打印警告而不是静默失败。
- 实测耗时主要在模型推理（3 次调用约 20 秒），工具是离线回放 0 ms。
- 想跑联网真实行情：去掉 `--mock`，但网页接口会限频/变动，不保证可复现。
- 想跑完整评测：`agent/` 下补入课程 `eval/`、`agent_eval/` 目录即可（题集不依赖 LLM 实现）。
- 本机后台（Wallpaper Engine / NVIDIA Broadcast）占用约 3 GB 显存；若换更大的 7B 模型，
  需先关掉这些后台，或设 `LLM_N_GPU_LAYERS=20` 做部分 offload。

---

## 七、实测记录（2026-12-09，RTX 4060 Laptop 8G / 16G 内存）

- 17:22 环境探测：CUDA 13.0，torch 2.14.1+cu126，transformers 5.22.2，llama-cpp-python 0.3.38。
- 17:27 27B 模型探针：加载成功但 63 token/65.6 秒，tool_calls 解析失败 → 弃用。
- 17:32 3B 模型下载完成（262.6 秒，1.96 GB）。
- 17:33 3B 工具调用探针：4.27 秒，文本格式输出 → 加兜底解析后还原成功。
- 17:34 端到端 Function Calling：2 步 / 0 失败 / 20.1 秒，答案正确带来源。
