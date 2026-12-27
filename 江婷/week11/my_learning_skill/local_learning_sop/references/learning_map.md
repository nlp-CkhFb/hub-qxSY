# 学习路径地图（week01 ~ week11）

> 本表只记**客观课程结构**：每周 PPT、课堂代码、作业目录与章节骨架。
> **当前读到哪、哪题待答不在这里**——那是本地 `state/学习进度总览.md` 的职责，避免两份真相源分叉。

## 1. 三轮路线

| 轮次 | 内容 | 推进规则 |
|---|---|---|
| 第一轮 · PPT 主导 | 逐页讲课件核心概念，一句话点到代码位置与影响范围，不展开锚点表 | 按周、按页顺序推进；开头给本周目录 + 本节目录 |
| 第二轮 · 完整代码 | 按依赖顺序系统学全部 py，每节开头先回顾对应课件页 | 某 py 对应的 PPT 小节**全部讲完**才讲该 py；按块讲、一次一块 |
| 第三轮 · 作业 | 对照课堂版，标清差异点、为什么改、影响范围 | 结合专病库 / 医学数据主线做迁移 |

## 2. 课程主线演进

`基本介绍 → 深度学习原理 → 常用组件 → 语言模型 → 大模型初探 → 分类（数据接入与分流）→ 信息抽取 → 文本匹配（去重与相似）→ Agent 与工具 → 知识层（RAG 与图谱）→ 记忆与技能`

工程骨架从 week06 起逐步加厚：`common / eval / service` → week07 加 `rule / bilstm_crf / bert / bert_pipeline / llm_zero_shot / llm_lora` → week09 加 `harness / modes(function_call, cli, mcp)` → week10 加 `knowledge` → week11 加 `memory / skills`。

## 3. 各周地图（课程根默认相对定位，可用 `COURSE_ROOT` 覆盖）

| 周 | 目录 | PPT（页数与骨架） | 课堂代码 | 作业 / hw 目录（排除项，仅导航） |
|---|---|---|---|---|
| week01 | `01基本介绍/week1-基本介绍/` | `AI行业基本介绍-上午.pptx` 31 页（AI 发展 / AI 能做什么 / NLP 通识 / 行业与职业 / AI Coding / Roadmap）；`机器学习基本介绍-下午.pptx` 56 页（什么是 ML / 有监督 / 深度学习 / 核心概念 / 无监督） | 无 | — |
| week02 | `02深度学习基本原理/week2-深度学习基本原理/` | `深度学习基本原理.pptx` 40 页（数学基础 13 页 / 核心原理与反向传播 / 神经网络构件 6 页 / 训练流程 3 页） | `TorchDemo.py`、`GradientDescent.py`、`DNNforward.py`、`Softmax.py`、`CrossEntropy.py` | `week02作业/`、`week02_hw/` |
| week03 | `03深度学习组件/week3-深度学习常用组件/` | `第三周深度学习组件.pptx` 39 页（导言 / Adam / Embedding / CNN / RNN-LSTM / 池化 / 归一化 / Dropout / 综合实战 5 页） | `Dropout.py`、`RNNforward.py`、`LSTMforward.py`、`embedding_padding_demo.py`；`语种识别实战/`（build_langid_dataset / demo_mixed_text / eval_langid / train_langid_cls） | `week03作业/`、`week03_hw/` |
| week04 | `04语言模型/week4-语言模型/` | `语言模型.pptx` 31 页（传统语言模型 5 / 神经网络语言模型 5 / 预训练语言模型 6 / 位置编码 / BERT Transformer 结构 8） | `tools/eval_ngram.py`、`export_bert_viz.py`、`export_ime_model.py`；`循环神经网络语言模型/language_model.py`、`pinyin_ime.py`；`bert/tokenizer.py`、`diy_bert.py`、`bert_embedding.py` | `week04作业/`（demo_continuation.py、transformer_lm.py、说明.md）、`week04_hw/` |
| week05 | `05大模型初探/week5-大模型初探/` | `从BERT到大模型.pptx` 45 页（文本生成 / BERT 为何不适合生成 / 三种架构范式 / 规模与效果 / SFT 8 / API 调用 10） | `deepseek_chat_demo/app.py`、`llm_failover/src/serve.py` | `week05作业/`（transformer_lm.py、demo_sft.py、sft.py、fit_check.py）、`week05_hw/` |
| week06 | `06分类任务/week6-数据接入与分流/` | `week6_数据接入与分流.pptx` 49 页（开场方法清单 / 任务定义与数据接入 / 基线实测 / BERT 微调与消融 / L3 Prompt / SFT+LoRA / L5 组合 / 评测与简历口径） | `code/` 下按方法分目录：`common`、`rule`、`tfidf`、`bert`、`llm_zero_shot`、`llm_api_zero_shot`、`llm_lora`、`eval`、`service`、`data`、`outputs` | `week06作业/`、`week06_hw/` |
| week07 | `07抽取任务/week7-信息抽取/` | `week7_信息抽取.pptx` 43 页（数据格式 / 序列标注 L0-L1 / CRF 与维特比 / L2 架构与子词对齐 / L3 Prompt 四个坑 / SFT+LoRA / L5 组合 / 评测与简历） | `code/` 下：`common`、`rule`、`bilstm_crf`、`bert`、`bert_pipeline`、`llm_zero_shot`、`llm_lora`、`eval`、`service`、`tools` | `week07作业/`、`code_hw/` |
| week08 | `08匹配任务/week8-文本匹配/` | `week8_去重与相似.pptx` 50 页（任务定义与 EDA / 架构与系统范式 / 数据组织与损失函数 / 训练 / 公式与选型 / L3 Prompt / 总图与系统组合 / 评测与简历） | `week8-文本匹配/code/`：`common`、`baseline`、`biencoder`、`crossencoder`、`llm_api_zero_shot`、`eval`、`service`、`tools` | `week08_hw/`（含 submit_week08 等） |
| week09 | `09Agent与工具/week9-Agent与工具/` | `week9_Agent与工具.pptx` 52 页（什么是 Agent 与 harness / 循环结构与出口 / 四类病与三态 / FC·CLI·MCP 三种接入 / 规则与报文 / 设计指标） | `code/`：`harness`、`modes(function_call, cli, mcp)`、`tools`、`common`、`eval`、`agent_eval`、`service` | `week09_hw/`、`week9_作业/` |
| week10 | `10RAG/week10-RAG与图谱/` | `week10_RAG与图谱.pptx` 39 页（解析与分块 6 / RAG 流程与向量库 9 / 评测与定位 / 图谱与建图 / 图题评测与收口） | `code/`：`knowledge`（parse/chunk/index/retrieve/extract_graph/graph_query/bench）、`harness`、`modes`、`tools`、`common`、`eval`、`service` | `week10_hw/` |
| week11 | `11记忆系统/week11-记忆与技能/` | `week11_记忆与技能.pptx` 42 页（记忆能力分类与窗口账本 / 总是加载 / 按需：索引披露·长期记忆·会话追加 / 压缩时机 / 压缩策略 / 代价与收口） | `code/`：`harness`（context.py 五块账本与五种策略、react.py 主循环）、`memory`（md 真相源 + SQLite 派生视图 + 四道闸）、`skills`（registry.py 三层披露 + 3 个 SKILL.md）、`tools`（7 工具）、`modes`、`service`、`eval`、`knowledge`；另有 `skills/` 两份教学 playbook（SKILL.md 写法范本） | 本周作业：自制一个自己用得上的 skill + 运行一套 harness 加载使用 → 即本目录 `my_learning_skill/` |

## 4. 导航用法

说「继续学习」时：先从本地 `state/学习进度总览.md` 拿到当前 `weekNN` 与节号 → 在上表定位本周 PPT 与代码/作业目录 → 按本周 PPT 的章节骨架切节 → 对照 `code_walkthrough.md` 的推进顺序判断当前 py 是否可讲。
