import datetime
import pandas as pd
import akshare as ak
import streamlit as st
from common.metrics import calculate_advanced_metrics


@st.cache_data(ttl=300, show_spinner=False)
def tool_find_hot_limit_up():
    try:
        zt_df = ak.stock_zt_pool_em(date=datetime.date.today().strftime("%Y%m%d"))
        if zt_df is None or zt_df.empty:
            return pd.DataFrame()
        lianban_df = zt_df[zt_df['连板数'] >= 2].copy()
        return lianban_df.sort_values(by='连板数', ascending=False)[
            ['名称', '代码', '连板数', '换手率', '所属行业']
        ].head(10)
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=600, show_spinner=False)
def get_watchlist_lhb(watchlist_str: str):
    if not watchlist_str:
        return pd.DataFrame()
    watchlist = [c.strip() for c in watchlist_str.replace("，", ",").split(",")]
    try:
        today = datetime.date.today()
        start = (today - datetime.timedelta(days=7)).strftime("%Y%m%d")
        end = today.strftime("%Y%m%d")
        df = ak.stock_lhb_detail_em(start_date=start, end_date=end)
        if df is not None and not df.empty:
            latest_date = df['上榜日'].max()
            result = df[(df['上榜日'] == latest_date) & (df['代码'].isin(watchlist))]
            if not result.empty:
                return result[['代码', '名称', '解读', '上榜原因']]
    except Exception:
        pass
    return pd.DataFrame()


def tool_check_risks(symbol: str) -> str:
    try:
        df = ak.stock_notice_report(symbol="全部", date=datetime.date.today().strftime("%Y%m%d"))
        if df is None or df.empty:
            return "未获取到今日公告数据。"
        stock_notices = df[df['代码'] == symbol]
        if stock_notices.empty:
            return "该股近期暂无最新公告。"
        recent_notices = stock_notices.head(3)['公告标题'].tolist()
        risk_keywords = ["减持", "质押", "立案", "问询", "亏损", "退市", "违规"]
        risks = [f"【发现风险】{t}" for t in recent_notices if any(kw in t for kw in risk_keywords)]
        return ("⚠️ 风险预警：\n" + "\n".join(risks)) if risks else (
            "✅ 近期公告正常：\n" + "\n".join([f"- {t}" for t in recent_notices])
        )
    except Exception:
        return "公告接口受限。"


def tool_position_advisor(symbol: str, cost_price: float, position_pct: float = 20.0, available_pct: float = 50.0) -> str:
    try:
        m = calculate_advanced_metrics(symbol, is_index=False)
        cur = float(m["最新价"])
        pnl = (cur / cost_price - 1) * 100 if cost_price > 0 else 0.0
        ma5 = float(m["MA5"])
        stop = float(m["止损位"])
        tp = float(m["止盈位"])

        result = f"📌 【持仓纪律审查】{symbol}\n"
        result += f"成本:{cost_price:.2f} | 现价:{cur:.2f} | 浮动盈亏:{pnl:.2f}%\n"
        result += f"MA5:{ma5:.2f}（{m['MA5状态']}） | MACD:{m['MACD']} | 量比:{m['量比']}\n"
        result += f"动态止损:{stop:.2f} | 动态止盈:{tp:.2f} | 当前仓位:{position_pct:.1f}%\n"

        add_ok = (cur > ma5) and (m["MACD"] == "金叉") and (m["量比"] >= 1.0) and (position_pct < 30)
        if add_ok:
            result += "✅ 加仓条件：站稳MA5、MACD未坏、量能不弱，可小仓分批（不超过总仓30%）。\n"
        else:
            result += "⛔ 加仓条件未满足：跌破MA5/死叉/量能弱/仓位已高，不盲目补仓。\n"

        result += (
            f"\n🔄 做T提示（必须先有底仓，T+1不能裸做）：\n"
            f"- 可用底仓比例约 {available_pct:.0f}%。新手不会做T建议不做。\n"
            f"- 反T（高抛接回）：若分时冲高远离分时均价且滞涨，可卖底仓一小部分，回落接回；不追高卖飞。\n"
            f"- 正T（低吸高抛）：若回踩 {ma5:.2f} 附近缩量不破，可小仓低吸，冲高卖掉等量底仓。\n"
            f"- 止损纪律：跌破 {stop:.2f} 不补仓、不做T，先减仓保命。\n"
        )
        return result
    except Exception as e:
        return f"持仓审查失败: {e}"