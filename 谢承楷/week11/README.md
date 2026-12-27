# Week 11 Skill & Harness 实战：`project_resume_audit`（本地开源合规体检与简历亮点提炼）

本项目围绕第 11 周「记忆系统与技能（Skill）+ Harness 工程」课程要求设计并实现：
1. **自制三层渐进式披露 Skill（`project_resume_audit`）**：把“本地项目开源规范检查 + 基于源码实证的 STAR 简历亮点提炼”固化为标准技能包（`SKILL.md` + `references/` + `scripts/`）。
2. **完整可控的本地 Harness**：实现 5 区块 Token 账本（`system / tools / skills / memory / history`）、上下文压缩与工具结果外置（`externalize` + `recall_result`）、ReAct 工具闭环，以及面向本地小参数模型的工具调用畸形修复与跳步拦截门禁。
3. **本地 3B 模型底座跑通**：基于本地 `Qwen2.5-3B-Instruct-Q4_K_M.gguf`（`llama-cpp-python` GPU 推理）在离线状态下完成全流程与三模式对照评测（亦可通过环境变量无缝切换至 OpenAI/DeepSeek 兼容接口）。

---

## 一、三层渐进式披露架构

| 层级 | 文件 / 方法 | 静态实测体积 | 注入时机 |
| :--- | :--- | :--- | :--- |
| **Tier 1（索引）** | `SKILL.md` Frontmatter (`skills/registry.py:index_block`) | **139 tokens** (233 chars) | 每轮常驻上下文（只保留名称、用途与触发提示） |
| **Tier 2（规程）** | `skills/project_resume_audit/SKILL.md` (`load_skill`) | **936 tokens** (1582 chars) | 命中 `triggers` 或模型判断需要时动态调用加载 |
| **Tier 3（细则与脚本）** | `references/hygiene_checklist.md` / `resume_rubric.md` / `scripts/scan_repo.py` | 505 + 429 tokens（脚本 0 token 入 prompt） | 仅在需要分级细则或确定性扫描时通过工具按需读取/执行 |

> **启动期 Token 对比**：完整技能包（`load_full_bundle`）共计 **1894 tokens**（3343 chars），而渐进式索引 Tier-1 仅 **139 tokens**，**启动阶段 Skill Token 节省率达 92.7%**。

---

## 二、核心目录结构

```text
2026-12-23_Week11_Skill与Harness作业/
├── common/
│   └── llm_client.py               # 本地 GGUF + OpenAI 统一客户端（含 <tool_call> 与畸形括号/引号修复）
├── harness/
│   ├── context.py                  # 五区块 Token 账本 & none/window/truncate/summary/externalize 压缩
│   └── react.py                    # ReAct 循环、三种 Skill 模式对照、取证防跳步门禁
├── skills/
│   ├── registry.py                 # 兼容第 11 周规范的技能注册、triggers 匹配、Tier-3 防穿越加载与 propose
│   └── project_resume_audit/
│       ├── SKILL.md                # Tier-2：5 步审计规程 + 固定 Markdown 模板 + 自检/避坑清单
│       ├── references/
│       │   ├── hygiene_checklist.md # Tier-3：风险分级细则与误报排查原则
│       │   └── resume_rubric.md     # Tier-3：STAR 写法规范与量化指标防编造四条铁律
│       └── scripts/
│           └── scan_repo.py        # Tier-3：确定性仓库体检 CLI/可导入扫描脚本（含脱敏机制）
├── tools/
│   └── audit_tools.py              # load_skill / read_skill_ref / scan_project / read_project_file / search_project_text / recall_result
├── tests/
│   └── test_skill_and_harness.py   # 8 项自动化回归单测
├── eval/
│   └── compare_skill_modes.py      # 静态预算测算 & 本地模型三模式对比评测脚本
├── main.py                         # CLI 主入口
├── requirements.txt
├── .env.example
├── .gitignore
└── LICENSE
```

---

## 三、本地 3B 模型真机工程适配亮点

在 `Qwen2.5-3B-Instruct-Q4_K_M` + `llama-cpp-python` 实测过程中踩中并解决了三个真实工程问题：
1. **重复惩罚导致的同键名 JSON 畸形与多调用解析**：外层 `{"name": "load_skill", "arguments": {...}}` 与内层参数 `"name"` 同名时，在 `repeat_penalty=1.15` 下小模型曾输出 `{"name: ": project_resume_audit"}`；且并发调用工具时偶发在同一 `<tool_call>` 块内用逗号分隔多个 JSON 并续写 `<tool_response>` 幻觉。通过三管齐下解决：
   - 工具参数改名为 `skill_name` 消除自回归重复惩罚冲突；
   - 在 `common/llm_client.py` 中实现 `_repair_kv_typos` + 深度为 3 的 BFS `_loads_loose` + `raw_decode` 多对象扫描；
   - 本地推理 `stop` 参数显式截断 `<tool_response>`，防止小模型自问自答。
2. **模板文本污染与跳步问题**：将全部参考细则（含案例对比）塞进首轮 Prompt 的 `full_skill` 模式下，小模型易受示例干扰产生误报；而给小模型加装“Harness 取证防跳步门禁”（未调用 `scan_project` 禁止直接收口）与工具结果引导后，渐进式模式完整走通 `load_skill -> scan_project -> 输出报告`。
3. **环境变量解耦**：`.env` / `.env.example` 与路径动态发现机制确保源码零个人绝对路径硬编码。

---

## 四、实测数据汇总

### 1. 自动化回归测试
运行 `unittest` 全套 **8 项**测试（涵盖渐进披露体积比、触发器、路径穿越防御、密钥脱敏、BFS 括号与畸形键值修复、`externalize` + `recall_result` 与 Mocked ReAct 闭环）：全部通过。

### 2. 本地 `Qwen2.5-3B-Instruct-Q4_K_M` 真机三模式对比
被审计目标项目：`F:\Antigravity\2026-12-19_日常订阅资讯聚合与溯源核查助手`（已存入 `eval/outputs/compare_report.json`）：

| 运行模式 | Step 1 Skill 区块占用 | 步数 | 调用工具序列 | 结构命中 | 真实表现观察 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `no_skill` | 0 tok (0.0%) | 3 | `scan_project`, `search_project_text` | **1/5** | 缺少开源风险分级与下一步清单，结构松散 |
| `progressive`（本文主推） | **188 tok (17.8%)** | 3 | `load_skill` -> `scan_project` | **5/5** | 精准识别 `BM25`、`Hybrid Retrieval`、`AlignmentVerifier` 与 `Accuracy 100.00%` 出处，启动省下 ~1719 tok Skill 空间 |
| `full_skill` | **1907 tok (75.0%)** | 2 | `scan_project` | **5/5** | 单技能即占去 75% 首轮窗口，且因模板过多出现“误报缺少 `.env.example`” |

---

## 五、快速运行指南

1. 复制 `.env.example` 为 `.env`，配置本地 `LLM_LOCAL_GGUF` 路径（或配置 `LLM_BACKEND=openai` 与 API Key）。
2. 安装依赖：
   ```bash
   pip install -r requirements.txt
   ```
3. 运行单测与静态预算测算：
   ```bash
   python -m unittest discover -s tests -v
   python eval/compare_skill_modes.py
   ```
4. 运行只读合规扫描器（Tier-3 确定性脚本）：
   ```bash
   python skills/project_resume_audit/scripts/scan_repo.py .
   ```
5. 启动完整本地 Skill + Harness 审计：
   ```bash
   python main.py --target <目标项目目录> --skill-mode progressive --strategy externalize
   ```
6. 复跑真机三模式对照实验：
   ```bash
   python eval/compare_skill_modes.py --live --target <目标项目目录> --modes no_skill,progressive,full_skill
   ```
