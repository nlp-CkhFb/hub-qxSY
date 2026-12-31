1. 盘中监测Agent工程代码目录

stock_agent/
├── app.py                      # Streamlit 主入口（UI + ReAct 循环）
├── config.py                   # 全局路径、SKILL_INDEX、指数字典、CSS
├── requirements.txt            # 依赖清单
├── skills/                     # 技能手册（你现有的 .md 直接挪进来）
│   ├── auction_gold_mining.md
│   ├── distribution_or_accumulation.md
│   ├── announcement_risk_scan.md
│   ├── private_discipline.md
│   ├── market_review_next_day.md
│   ├── tail_market_selection.md
│   ├── ladder_rotation_weak_to_strong.md
│   ├── position_add_and_t.md
│   └── beginner_review_checklist.md
├── my_focus.txt                # 自选股
├── my_notes.txt                # 个人复盘笔记
├── daily_plan.txt              # 每日计划便签（运行后自动生成）
├── common/                     # 公共数据与基础计算层
│   ├── __init__.py
│   ├── utils.py                # 交易日等通用工具
│   ├── data_engine.py          # K线、全市场快照、重试+新浪兜底
│   └── metrics.py              # MA/MACD/布林/ATR/缺口/买卖区
├── tools/                      # Agent 工具层（Function Calling）
│   ├── __init__.py
│   ├── skill_tool.py           # read_skill
│   ├── market_tools.py         # 竞价、大盘复盘、尾盘、连板梯队
│   └── stock_tools.py          # 连板池、龙虎榜、公告排雷、持仓做T
└── agent/                      # Agent 注册层
    ├── __init__.py
    └── registry.py             # tools_schema + tool_map


后续修改方法：

1.改数据源/缓存 → common/data_engine.py

2.改指标公式 → common/metrics.py

3.加新战法/改口径 → 只改 skills/*.md，最多在 config.py 加索引

4.加新工具 → tools/ 写函数 + agent/registry.py 注册

4.改界面布局 → 只改 app.py