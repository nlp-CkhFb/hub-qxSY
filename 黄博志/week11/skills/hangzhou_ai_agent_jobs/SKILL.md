---
name: hangzhou_ai_agent_jobs
description: 收集杭州近一周/近一个月发布的 AI Agent 岗位，汇总 BOSS直聘、猎聘等公开岗位页，并输出独立表格（Markdown/CSV/XLSX）
when_to_use: 用户要求查找、收集或整理杭州的 AI Agent/智能体岗位，尤其是限定近一周或近一个月的招聘信息时
triggers: AI Agent,智能体,杭州,岗位,招聘,近一周,近一个月,求职,找工作,招聘信息
version: 1
---

# 杭州 AI Agent 岗位收集

## 目标与固定条件

- **目的地**：杭州。北京/杭州等双地点岗位保留，但在“公司/岗位”里如实呈现，不改成只写杭州。
- **关键词**：`AI Agent`、`AI agent`、`Agent 开发`、`智能体`、`多智能体`、`Agentic`。
- **时间**：以运行当天为基准。`week` = 滚动 7 天，`month` = 滚动 30 天。
- **来源**：自动发现层使用 360 搜索里的 **BOSS直聘 / 猎聘公开岗位页**。搜索结果
  `data-mdurl` 给出详情页直链；猎聘候选会再打开详情页，用 JSON-LD 的 `datePosted`
  校正真实发布日期并补全公司/薪资/经验/学历；BOSS 详情页有安全校验，保留搜索索引日期。
- **禁止**：不要把搜索索引日期说成“站点实时发布时间”，不要编造缺失的公司、薪资或链接。

## 运行流程

1. **先让 harness 路由**：用户问题应当能命中本技能。若未命中，先让用户明确说出
   “杭州 AI Agent 岗位/近一周招聘/近一个月招聘”，不要绕过技能自己猜。
2. **运行采集命令**（在项目根目录）：

   ```powershell
   python cli.py collect --period all
   ```

   只需要一个窗口时把 `--period` 换成 `week` 或 `month`。
   需要更全时加 `--pages 2`；需要复现某一天时加 `--today YYYY-MM-DD`。
   360 触发验证码/访问异常时程序会停止后续查询并提示；此时**不要反复重试**。
   如果之前已有 `collect` 产出的 JSON 候选，可以只复核这些候选（不重新搜索）：

   ```powershell
   python cli.py reprocess outputs/YYYYMMDD/month/hangzhou-ai-agent-jobs-month.json --period all
   ```

3. **看 harness 输出**：确认打印了 `harness 已加载技能：hangzhou_ai_agent_jobs`，
   并检查候选数、命中数，以及是否有搜索源/补全警告。
4. **读表格文件**：不要凭记忆补岗位。打开 `outputs/YYYYMMDD/week/` 与
   `outputs/YYYYMMDD/month/` 下生成的 `hangzhou-ai-agent-jobs-*.md`（机器处理用 CSV/XLSX）。
5. **抽检直链**：至少挑每条来源的前 2 条详情页链接，确认岗位仍然在招、地点确实包含杭州。
   发现失效就标记，不要为了凑数保留。
6. **交付**：把 Markdown 表格路径贴给用户；如果用户要表格文件，优先给 XLSX 和 CSV。

## 筛选口径

- 杭州：`city`、标题或摘要中必须出现“杭州/Hangzhou”。
- Agent：标题或摘要必须命中 Agent/智能体相关表达；销售、保险、外卖等明确无关岗位排除。
- 时间：`posted_date` 在 `[今天 - 天数, 今天]` 内。猎聘优先用详情页真实发布日期，
  BOSS 只能用搜索索引日期，表格的“日期口径”列会逐条标明。
- 去重：按详情页 URL 去掉查询参数后去重；标题/公司只能在无 URL 时兜底。
- 排序：发布日期倒序，同日按来源、公司、岗位排序。

## 输出格式

### 独立表格

每次采集在 `outputs/YYYYMMDD/<period>/` 下生成四个互不混住的文件：

- `hangzhou-ai-agent-jobs-<period>.md`：人看的表格 + 采集说明
- `hangzhou-ai-agent-jobs-<period>.csv`：Excel 可打开，UTF-8-SIG
- `hangzhou-ai-agent-jobs-<period>.xlsx`：带表头样式、冻结首行、筛选器
- `hangzhou-ai-agent-jobs-<period>.json`：原始结构化记录与元数据

主表列固定为：

```text
序号 | 岗位 | 公司 | 城市 | 薪资 | 经验 | 学历 | 发布日期 | 日期口径 | 来源 | 链接
```

另有 CSV/JSON 保留 `证据摘要`、`搜索词` 便于复核。

### 给用户的答复

```text
本次按 <起始日> 至 <今日> 收集，共 <N> 条。
已生成：
- 周表：<路径>
- 月表：<路径>

说明：猎聘日期来自详情页 datePosted，BOSS 日期来自 360 搜索索引摘要；
投递前请打开详情页确认仍在招。
```

## 自检

- [ ] harness 输出的“已加载技能”包含 `hangzhou_ai_agent_jobs`
- [ ] 周表和月表分开存放，没有被合并成同一张表
- [ ] 每条都有详情页 URL；没有 URL 的岗位不能进主表
- [ ] 杭州条件、Agent 条件、时间窗口都经过 `jobradar/filters.py`
- [ ] 日期口径逐条标注，猎聘详情页补全成功时写 datePosted，否则写搜索索引日期
- [ ] 缺失字段写“未披露”，没有猜测

## 常见坑

- 360 搜索的 `adv_t` 时间参数是字符串：`w`=近一周、`m`=近一月，不是数字 `3`。
  即使带了时间参数，结果里仍可能出现更早日期，必须用本地日期窗口再次过滤。
- BOSS直聘/猎聘的搜索页和 API 有反爬/登录校验；本技能的自动链路是“搜索引擎发现 +
  公开详情页直链”，不是伪造登录态抓接口。
- 昵称/代招公司很常见，公司字段照摘要写，不要自行补全成真实雇主。
- 搜索摘要里的“薪资:”可能为空；空值写“未披露”，不要按岗位级别估算。
- 同一岗位在 BOSS 有 www/m 两种域名，按 URL 去重前先调用 `normalize_url` 去掉参数。
- 本技能只做岗位信息收集，不做简历投递、账号登录或绕过验证码。
