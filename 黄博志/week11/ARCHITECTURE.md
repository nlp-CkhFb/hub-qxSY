# 架构设计：hs-jobradar

## 1. 定位

一个给个人用的“杭州 AI Agent 岗位雷达”。目标不是做招聘网站的爬虫框架，而是把
**“技能（怎么找、怎么筛、怎么交付）”与“采集（去哪拿数据）”分开**：

- 技能说明在 `skills/hangzhou_ai_agent_jobs/SKILL.md`，由 harness 按需加载；
- 采集源可以替换：当前是 360 搜索发现层 + 猎聘详情补全层；
- 输出永远是“可复核的表格”，不是口头结论。

工程分层直接参考 week11 的 `code/`：`harness/` 放运行壳，业务模块独立，`tests/` 离线断言，
文档写清机制、口径、限制和坑。

## 2. 从 week11 继承的三件事

| week11 的做法 | 本项目的实现 | 为什么这样做 |
|---|---|---|
| 技能索引常驻、正文按需加载 | `skill_loader.context_for()` 只给索引；命中 `triggers` 后才返回 `body` | 上下文预算有限；技能正文越长，越不能每轮都塞 |
| 触发词与“何时用”分离 | frontmatter 里 `when_to_use` 给人看，`triggers` 给规则匹配 | 自然语言描述不适合直接做匹配，显式触发词更可控 |
| 数字标口径 | 每条岗位带 `date_basis`，报表单列“日期口径” | 索引日期 ≠ 发布时间；不标口径就会把旧岗位当新岗位 |

## 3. 组件与调用链

```text
cli.py
 ├─ skills      → list_skills() + index_block()
 ├─ collect     → JobRadarHarness(outputs_root)
 └─ reprocess   → 读 JSON → Job.from_dict() → harness.reprocess()

harness/runner.py
  JobRadarHarness.prepare(question)      # 匹配技能；未命中抛 RuntimeError
  JobRadarHarness.run(...)               # 调 jobradar.pipeline.collect()
  JobRadarHarness.reprocess(...)         # jobs_override + force_enrich=True

jobradar/pipeline.py::collect
  So360Source.search()                   # 只负责发现，不负责时间窗口
  LiepinDetailEnricher.enrich()          # 只改猎聘候选的字段
  filter_jobs()                          # 唯一入表闸门
  write_reports()                        # week / month 独立目录
```

### 3.1 发现层 `jobradar/sources/so360.py`

- 入口：`So360Source.search(queries, pages, today, time_range)`；
- 查询：`https://www.so.com/s?q=...`，`adv_t=w`（周）/`m`（月）；
- 解析：`li.res-list` → 只保留 `zhipin.com` / `liepin.com` 直链（优先 `data-mdurl`）；
- 反爬：命中 `访问异常页面` / `qcaptcha` / `请输入验证码` 时置 `blocked=True`，
  后续查询立即停止，并把原因放到 `last_error`；
- 缓存友好：使用 `Session.trust_env=False` + 显式空代理，避免本机代理不可用导致全部超时。

### 3.2 补全层 `jobradar/enrich.py`

- 只处理 `liepin.com/a/<id>.shtml` 形式的猎聘详情页；
- 抓取页面里的 `JobPosting` JSON-LD，解析 `datePosted`、招聘方、薪资、经验、学历；
- 成功后 `date_basis="猎聘详情页发布日期（JSON-LD datePosted）"`，并在 `evidence` 留痕；
- 失败时保留原日期口径，绝不用缺失值覆盖已有值。

### 3.3 筛选层 `jobradar/filters.py`

- 杭州：`city` / 标题 / 摘要需出现“杭州”或 `Hangzhou`；
- Agent：标题或摘要命中 Agent / 智能体 / 多智能体 / Agentic 等表达；
- 时间：`posted_date` 在 `[today - days, today]`；
- 去重：详情页 URL 去参数后归一，URL 相同只留证据更完整的一条。

### 3.4 报表层 `jobradar/report.py`

- 主表 11 列：`序号 | 岗位 | 公司 | 城市 | 薪资 | 经验 | 学历 | 发布日期 | 日期口径 | 来源 | 链接`；
- CSV/XLSX 额外保留 `证据摘要`、`搜索词`，便于复核；
- XLSX 带表头样式、冻结首行、筛选器；缺 `openpyxl` 时只跳过 xlsx，不中断 md/csv/json；
- 周期目录隔离：`outputs/YYYYMMDD/week/` 与 `outputs/YYYYMMDD/month/`。

## 4. 数据模型（`jobradar/models.py`）

| 字段 | 含义 |
|---|---|
| `title/company/city` | 归一化后的岗位、公司、城市 |
| `salary/experience/education` | 缺失为空，报表显示“未披露” |
| `posted_date/date_text/date_basis` | 发布日期、原始日期文本、口径 |
| `source/source_site/url` | 来源名、站点、详情直链 |
| `search_query/evidence` | 触发词与摘要证据 |
| `collected_at/raw_title/extra` | 采集时间、原始标题、扩展信息 |

`Job.to_dict()` 日期转为 ISO 字符串；`Job.from_dict()` 过滤未知字段，使旧 JSON 可被
`reprocess` 读取。

## 5. 关键决策

1. **不在本地猜发布日期**：只解析页面明确给出的日期；解析不出即 `None`，由筛选器排除，
   不按“几天前”反推。
2. **周/月分别筛，不合并**：同一个候选可以同时出现在周表和月表，但文件路径不混住；
   用户要的就是两份独立表格。
3. **发现与核验分离**：360 只负责发现，猎聘详情负责校正日期；BOSS 详情拿不到就老实
   写索引日期。宁可标口径，不假装是实时发布时间。
4. **不绕反爬**：不用 Playwright 伪装登录、不碰验证码；触发验证码就停，并把已采候选
   保留下来供复核。
5. **离线可复核**：`reprocess` 用已保存 JSON 重新筛选/写表，避免反爬导致数据丢失；
   这也是“记忆的进出管理”在项目里的最小实现。

## 6. 已知限制

- 360 搜索是间接索引，覆盖不全；不能保证发现所有 BOSS/猎聘岗位。
- BOSS 岗位日期只有索引日期；猎聘若个别详情页缺 JSON-LD，也退回索引日期。
- 某些“杭州”岗位其实是全国/双地点招聘，以详情页为准；本项目保留原文城市信息。
- 仅输出公开岗位信息，不处理登录、投递、聊天、简历等需要账号的动作。
- 周窗口为 0 是合法结果：说明当前索引里没有近 7 天发布的杭州 Agent 岗位。

## 7. 测试策略

- 不联网、不依赖真实反爬环境；用构造 HTML / 固定 `Job` 断言；
- 每个抓手一个测试：日期解析、筛选、去重、360 解析与时区参数、反爬识别、
  猎聘 JSON-LD、补全后按新日期过滤、技能命中/未命中、输出文件落盘。

## 8. 后续可扩展点

- 增加“猎聘搜索页 + 已授权登录态”的独立适配器（当前不做，避免绕校验）；
- 多搜索源（Bing/百度/其他）做发现层冗余；
- 将 `outputs` 的历史 JSON 做增量去重，只把新候选写入某张表；
- 用定时任务按周运行并推送 Markdown 摘要。
