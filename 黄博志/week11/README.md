# 杭州 AI Agent 岗位雷达（hs-jobradar）

> 一个自用的岗位信息采集工程：用 **harness 加载 SKILL.md**，按“近一周 / 近一个月”
> 两个窗口收集**杭州**的 AI Agent 岗位，并把结果写成**互不混住**的独立表格。
> 参考 week11《记忆与技能》的“技能索引常驻、正文按需加载”和“每个数字都标口径”的写法。

## 它解决什么问题

| 需求 | 本项目的做法 |
|---|---|
| 只在杭州 | 标题/摘要出现“杭州”，并排除非 Agent 岗位 |
| 只要近一周/近一月 | `week=7 天`、`month=30 天`，滚动窗口，本地二次过滤 |
| 来源为知名招聘网站 | 360 搜索发现 **BOSS直聘 / 猎聘**公开岗位页；猎聘再进详情页校日期 |
| 用 harness 加载 skill | `harness/skill_loader.py` 做索引常驻、触发词匹配、正文按需加载 |
| 结果单独存放 | `outputs/YYYYMMDD/week/` 与 `outputs/YYYYMMDD/month/` 各自四件套 |

## 快速开始

环境：Python 3.10+（Windows / PowerShell 可用）。

```powershell
python -m pip install -r requirements.txt

# 1) 看 harness 是否加载了我的技能
python cli.py skills --show-body

# 2) 采集：两个窗口一次跑完
python cli.py collect --period all --today 2026-12-25

# 3) 如果 360 已触发验证码，用之前保存的 JSON 做离线复核与写表（不重新搜索）
python cli.py reprocess outputs/20261225/month/hangzhou-ai-agent-jobs-month.json --period all --today 2026-12-25
```

输出（每次运行自动建日期目录）：

```text
outputs/20261225/week/hangzhou-ai-agent-jobs-week.md
outputs/20261225/week/hangzhou-ai-agent-jobs-week.csv
outputs/20261225/week/hangzhou-ai-agent-jobs-week.xlsx
outputs/20261225/week/hangzhou-ai-agent-jobs-week.json
outputs/20261225/month/hangzhou-ai-agent-jobs-month.md
...
```

## 核心机制

```text
用户问题
  └─ JobRadarHarness.prepare()        # 只读技能索引，匹配 triggers 后才读 SKILL.md 正文
       ├─ 未命中 → 直接报错，不猜意图
       └─ 命中 → collect()
             ├─ So360Source        # 360 搜索发现 BOSS/猎聘公开详情页
             ├─ LiepinDetailEnricher  # 猎聘 JSON-LD 的 datePosted / 公司 / 薪资 / 城市
             ├─ filter_jobs        # 杭州 + Agent + 时间窗口
             └─ write_reports      # 周表 / 月表独立输出 md/csv/xlsx/json
```

和 week11 的对应关系：

| week11 概念 | 本项目落点 |
|---|---|
| 技能索引常驻、正文按需 | `harness/skill_loader.py`：`list_skills` / `match` / `load` / `context_for` |
| ReAct 主循环 | `harness/runner.py`：`JobRadarHarness.run()` 先 prepare 再执行 |
| 记忆的进出管理 | `outputs/.../json` 保存候选；`reprocess` 可重新筛选而不丢原始记录 |
| “数字必须有口径” | 每条岗位带 `date_basis`，表格里有“日期口径”列 |

## 目录结构

```text
hs-jobradar/
├─ cli.py                          # 命令行入口：skills / collect / reprocess
├─ harness/
│  ├─ skill_loader.py              # SKILL.md 解析、索引、触发词匹配
│  └─ runner.py                    # 先加载技能，再执行采集流水线
├─ jobradar/
│  ├─ models.py                    # Job 数据模型（日期/口径/原文/证据）
│  ├─ parse.py                     # 日期、摘要、公司名清洗
│  ├─ filters.py                   # 杭州/Agent/时间/去重规则
│  ├─ sources/so360.py             # 360 搜索发现层 + 反爬识别
│  ├─ enrich.py                    # 猎聘详情页 JSON-LD 补全
│  ├─ pipeline.py                  # 采集→补全→筛选→写表
│  └─ report.py                    # md/csv/xlsx/json 导出
├─ skills/
│  └─ hangzhou_ai_agent_jobs/
│     └─ SKILL.md                  # 我的技能（触发、步骤、口径、自检、坑）
├─ tests/                          # 14 项离线测试，不联网
├─ outputs/                        # 已生成的结果表格（按日期/周期分目录）
├─ ARCHITECTURE.md                 # 架构、数据流、关键决策
└─ requirements.txt
```

## 日期口径（重要）

- **猎聘**：进详情页解析 JSON-LD，使用 `datePosted`，表格写
  `猎聘详情页发布日期（JSON-LD datePosted）`。
- **BOSS直聘**：详情页有安全校验，自动链路拿不到真实发布时间，只能使用 360 搜索结果
  摘要里的日期，表格写 `360搜索索引日期（非站点实时发布时间）`。
- 两个窗口是**滚动区间**：`week` 含今天在内往前 7 天，`month` 含今天在内往前 30 天；
  入表条件为 `today - days <= posted_date <= today`。
- 索引日期不等于站点实时发布时间；投递前请点开原链接，以详情页显示为准。

## 已知限制（如实写）

1. **反爬**：BOSS直聘/猎聘的搜索页和登录接口有校验，本项目不伪造登录态、不绕验证码。
   自动链路是“搜索引擎发现公开岗位页”。360 触发 `访问异常页面/qcaptcha` 时程序停止后续
   搜索，并提示使用已有 JSON 走 `reprocess`，不要高频重试。
2. **周窗口可能为 0**：搜索结果里最新岗位通常已经在 10 天前；这不是漏采，而是当前
   索引里没有更近的杭州 Agent 岗位。周表和月表会如实分开。
3. **字段缺失**：公司、薪资、经验、学历缺失时写“未披露”，不推算。
4. **只做收集**：不投简历、不登录账号、不代填表单、不绕验证码。
5. **无浏览器依赖**：不依赖 Playwright/Selenium/Chrome；只需要 `requests` 与 `bs4`。

## 测试

```powershell
python -m pytest tests -q -p no:cacheprovider
```

测试全部离线：日期解析、规则筛选、360 反爬/时间参数、技能注册与未命中、猎聘 JSON-LD
补全及“用补全日期过滤”、独立表格写入。

## 参考

实现风格与分层参考 `D:\八斗\week11\第十一周 记忆系统\week11-记忆与技能\code`：
技能是“索引 + 按需正文”，代码按 harness / 业务分层，文档中写清口径、限制与踩坑。
