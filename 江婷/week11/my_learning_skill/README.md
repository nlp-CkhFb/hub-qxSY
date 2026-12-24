# week11 作业：自制「本地学习接续」skill + 最小 harness

**作业要求**：自己制作一个自己用得上的 skill，然后运行一套 harness 来加载使用它。
**本作设定**：单机本地版——假设课程资料、进度、笔记都存放在本机磁盘，不做跨端或云端同步。把「每次继续学习」的固定流程加上 week01~week11 的路径地图写成一个 skill，再用最小 harness 真跑通「索引常驻 → 触发命中 → 正文按需 → 引用按需 → 读本地真相源 → 动作输出 / 写回」整条链。

## 1. 设计边界（最重要的一个决定）

| 放在 skill 里（稳定流程） | 不放在 skill 里（易变状态） |
|---|---|
| 本地真相源读取、进度判定、备课目录、讲解标准、按块讲码、结尾闭环、写回本地、排除项与红线、week01~11 客观路径地图 | 当前读到第几页、哪道检查题待答、笔记正文 |

对应 week11 课件第 11、18、41 页：**skill 是「怎么做」，本地 `state/学习进度总览.md` 是「唯一真相源」**。harness 每轮把真相源读出来注入上下文，讲完写回并刷新派生视图，会话之间不丢状态。

> 本作业内的 `state/` 是**隔离的示例状态**，不读写你的真实课程笔记或学习进度。

## 2. 目录

```
my_learning_skill/
├── local_learning_sop/            ← skill 本体（可拷进 ~/.workbuddy/skills/）
│   ├── SKILL.md                  第一层索引(frontmatter) + 第二层正文(步骤/红线/验收)
│   └── references/               第三层：按需读
│       ├── local_state.md        本地真相源约定、进度判定、排除项、运行环境
│       ├── teaching_quality.md   备课目录、开场三件套、讲解质量标准、图片纪律
│       ├── code_walkthrough.md   PPT→py 推进顺序、按块讲码、逐行四问、已否决形式
│       ├── learning_map.md       week01~11 PPT / 课堂代码 / 作业目录与章节骨架
│       └── pitfalls.md           本地单机踩坑表（现象 → 根因 → 解法）
├── state/                         ← 本地真相源（作业内示例，与真实进度隔离）
│   ├── 学习进度总览.md            当前位置 / 下一节 / 检查题
│   ├── week04-复习笔记.md         各周笔记，新周按 weekNN 命名追加
│   └── manifest.json             sha256 派生视图，由脚本自动刷新
├── harness/run.py                最小 harness：三层披露 + 本地真相源工具 + 可选写回
├── scripts/check_local.py        验收检查器：真相源完整、sha256 一致、排除项合规
├── tests/test_skill_harness.py   离线自测
├── outputs/verification.json     真跑出的验证记录
└── README.md
```

## 3. 怎么跑（默认离线，不联网、不花钱）

在 `my_learning_skill/` 目录下执行：

```bash
python3 scripts/check_local.py --refresh     # 改过 state 后刷新派生视图
python3 scripts/check_local.py               # 本地真相源验收
python3 tests/test_skill_harness.py          # 28 项离线自测
python3 harness/run.py "继续学习" --verify    # 跑 harness 并生成验证记录
python3 harness/run.py "继续学习" --save      # 把本轮输出写回本地 week 笔记并刷新 manifest
python3 harness/run.py "week04 代码该怎么按块讲"
```

> 需要真 tokenizer 计数时，设置 `TOKENIZER_PATH` 指向含 `tokenizer.json` 的 `Qwen3-0.6B` 目录；没有就用估算计数，harness 会明确标口径，不与实测数字混用。
> 课程根默认从脚本位置向上找含 `01基本介绍` 的目录，可用 `COURSE_ROOT` 覆盖；不写死个人绝对路径。

## 4. 实测结果（估算计数口径）

详见 `outputs/verification.json`。

| 输入 | L1 索引 | L2 正文 | L3 引用 | 本地真相源 | 本轮加载 / 全量 | 节省 |
|---|---:|---:|---|---:|---:|---:|
| 继续学习 | 86 | 988 | `local_state.md` 748 | 308 | 2,130 / 5,515 | 61.4% |
| 下一节讲什么 | 86 | 988 | `learning_map.md` 1,840 | 308 | 3,222 / 5,515 | 41.6% |
| week04 代码该怎么按块讲 | 86 | 988 | `code_walkthrough.md` 557 + `learning_map.md` 1,840 | 308 | 3,779 / 5,515 | 31.5% |
| 不相关问题（年报对比） | 86 | 0 | 无 | 308 | 394 / 5,515 | 92.9% |

`tests/test_skill_harness.py`：**28 通过 / 0 失败**；`scripts/check_local.py`：**13 通过 / 0 失败**。

## 5. 与 week11 课程机制的对应

| 课程里的概念 | 本作落点 |
|---|---|
| 三层渐进式披露 | `index_block()` 常驻；`match()` + `load()` 取正文；`references/` 按问题路由，最多 2 份 |
| `when_to_use` 与 `triggers` 分离 | frontmatter 里 description/when_to_use 写人话，triggers 写用户真会说的短词，避免第 17 页「整句匹配 0 命中」的坑 |
| 索引常驻 vs 全量注入 | harness 逐层报账，真相源单列 `state_tokens`，与 `code/README.md` 的 token 账本同口径 |
| 真相源与派生视图 | 本地 `state/` 两份 Markdown = 真相源，`manifest.json` = sha256 派生视图；skill 只装流程 |
| 会话只追加 | `--save` 把每轮结果追加到 `state/weekNN-复习笔记.md` 的「## 接续记录」，不覆盖历史 |
| 写入四道闸 | 排除项过滤（hw / 音频）、检查题未答不推进、写回后刷新 manifest、`check_local.py` 验收 |
| 脚本能查的不要靠眼睛 | sha256 一致性、复选框格式、当前周笔记存在性均由脚本核对 |

## 6. 用 DeepSeek 真跑讲解（可选，需自备 Key）

harness 已内置本地真相源读取与写回，因此配好 Key 后它就能独立接续，不再依赖额外工具链：

```bash
export DEEPSEEK_API_KEY=sk-xxxx          # 或 LLM_API_KEY
export LLM_BASE_URL=https://api.deepseek.com
export LLM_MODEL=deepseek-v4-flash
python3 harness/run.py "继续学习" --save
```

不配 Key 时走离线模式，直接输出进度判定与 5 步动作清单，不产生任何费用。

## 7. 装进 WorkBuddy 真正使用（可选）

把 `local_learning_sop/` 整个目录复制到 `~/.workbuddy/skills/`；之后说「继续学习」，WorkBuddy 会自动加载这份 skill。注意此时它读的是你自己的真实进度，与本作业的示例 `state/` 无关。

## 8. 已知限制

- 只处理文本上下文：PPT 逐页原图需要宿主环境展示，harness 本身不渲染图片。
- 单轮调用，没有跨会话历史；状态延续完全依赖 `state/` 里的文件，所以「读真相源 → 写回」两步不能省。
- 若自行改动 `local_learning_sop/SKILL.md` 的 frontmatter，请保持 `name` 为 snake_case、每个字段单行，与课程 `code/skills/registry.py` 的解析格式一致。
