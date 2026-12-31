import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SKILLS_DIR = os.path.join(BASE_DIR, "skills")

INDEX_DICT = {
    "上证指数": "000001",
    "深证成指": "399001",
    "创业板指": "399006",
    "沪深300": "000300"
}

SKILL_INDEX = """
可用技能索引（仅需正文时调用 read_skill 读取，不要凭空猜规则）：
- auction_gold_mining：9:25集合竞价掘金，筛选强势股并给竞价锚定区间
- distribution_or_accumulation：结合K线/量比/MACD判断主力吸筹还是出货
- announcement_risk_scan：公告排雷，识别减持/立案/问询等风险
- private_discipline：我的私人交易铁律与止损纪律（支持 section：stop_loss / no_chasing / position）
- market_review_next_day：大盘复盘与次日情景分析
- tail_market_selection：尾盘选股扫描（14:30–14:50）
- ladder_rotation_weak_to_strong：连板梯队、板块轮动、高标晋级率、二板弱转强
- position_add_and_t：持仓加仓/做T纪律审查
- beginner_review_checklist：新手每日复盘清单
"""

GLOBAL_CSS = """
    <style>
        div[data-testid="stMetricValue"] { font-size: 18px !important; }
        div[data-testid="stMetricLabel"] { font-size: 12px !important; }
    </style>
"""