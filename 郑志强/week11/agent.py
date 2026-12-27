import streamlit as st
import json
import os
import datetime
import time
import re
import pandas as pd
import numpy as np
import akshare as ak
import requests
from openai import OpenAI
import plotly.graph_objects as go
from plotly.subplots import make_subplots

os.environ["http_proxy"] = ""
os.environ["https_proxy"] = ""

# 注入全局 CSS，缩小指标字体
st.markdown("""
    <style>
        div[data-testid="stMetricValue"] { font-size: 18px !important; }
        div[data-testid="stMetricLabel"] { font-size: 12px !important; }
    </style>
""", unsafe_allow_html=True)

# ============================================================
# 0. Skill 索引与读取
# ============================================================
SKILLS_DIR = "skills"

SKILL_INDEX = """
可用技能索引（仅需正文时调用 read_skill 读取，不要凭空猜规则）：
- auction_gold_mining：9:25集合竞价掘金，筛选强势股并给竞价锚定区间
- distribution_or_accumulation：结合K线/量比/MACD判断主力吸筹还是出货
- announcement_risk_scan：公告排雷，识别减持/立案/问询等风险
- private_discipline：我的私人交易铁律与止损纪律（支持 section：stop_loss / no_chasing / position）
"""

def read_skill(name: str, section: str = "") -> str:
    """读取 skills/<name>.md 正文；private_discipline 会自动追加 my_notes.txt"""
    if not re.fullmatch(r"[a-zA-Z0-9_]+", str(name)):
        return "技能名不合法。"
    path = os.path.join(SKILLS_DIR, f"{name}.md")
    if not os.path.exists(path):
        return f"未找到技能文档：{name}"

    try:
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
    except Exception as e:
        return f"读取技能失败：{e}"

    # 私人纪律：兼容你原来的 my_notes.txt
    if name == "private_discipline" and os.path.exists("my_notes.txt"):
        try:
            with open("my_notes.txt", "r", encoding="utf-8") as f:
                extra = f.read().strip()
            if extra:
                content += f"\n\n## 我的历史复盘笔记\n{extra}"
        except Exception:
            pass

    if section:
        marker = f"## {section}"
        if marker in content:
            content = marker + content.split(marker, 1)[1]
        else:
            return f"技能 {name} 中没有 section：{section}"

    return content[:4000]

# ============================================================
# 1. 数据引擎
# ============================================================
@st.cache_data(ttl=600, show_spinner=False)
def get_daily_kline(symbol: str, is_index: bool = False, days: int = 120) -> pd.DataFrame:
    df = pd.DataFrame()
    try:
        if is_index:
            index_code = f"sh{symbol}" if symbol.startswith('000') else f"sz{symbol}"
            df = ak.stock_zh_index_daily(symbol=index_code)
            df = df[['date', 'open', 'close', 'high', 'low', 'volume']]
        else:
            df = ak.stock_zh_a_hist(symbol=symbol, period="daily", adjust="qfq")
            df = df[['日期', '开盘', '收盘', '最高', '最低', '成交量']]
            df.columns = ['date', 'open', 'close', 'high', 'low', 'volume']
        for col in ['open', 'high', 'low', 'close', 'volume']:
            df[col] = df[col].astype(float)
    except:
        pass

    if df.empty:
        try:
            qq_code = f"sh{symbol}" if (symbol.startswith('6') or is_index) else f"sz{symbol}"
            url = f"http://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={qq_code},day,,,{days},qfq"
            data = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=5).json()
            kline_data = data["data"][qq_code]["qfqday"]
            cleaned_data = [row[:6] for row in kline_data]
            df = pd.DataFrame(cleaned_data, columns=["date", "open", "close", "high", "low", "volume"])
            for col in ['open', 'high', 'low', 'close', 'volume']:
                df[col] = df[col].astype(float)
        except:
            raise RuntimeError("获取行情失败。")

    df = df.tail(days).reset_index(drop=True)

    # 融入盘中实时数据（腾讯单股快照）
    try:
        today_str = datetime.date.today().strftime("%Y-%m-%d")
        if df.iloc[-1]["date"] != today_str and not is_index:
            qq_code = f"sh{symbol}" if symbol.startswith("6") else f"sz{symbol}"
            r = requests.get(
                f"http://qt.gtimg.cn/q={qq_code}",
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=3
            )
            txt = r.text
            if '="' in txt:
                parts = txt.split('="')[1].split('~')
                if len(parts) > 35:
                    latest_close = float(parts[3])
                    open_p = float(parts[5])
                    high_p = float(parts[33])
                    low_p = float(parts[34])
                    vol = float(parts[6]) * 100
                    new_row = {
                        "date": today_str, "open": open_p, "close": latest_close,
                        "high": high_p, "low": low_p, "volume": vol
                    }
                    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    except Exception:
        pass

    return df.tail(days).reset_index(drop=True)

# ============================================================
# 2. 连板、龙虎榜、排雷工具
# ============================================================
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
    except:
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
    except:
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
    except:
        return "公告接口受限。"

# ============================================================
# 3. 核心计算与竞价工具
# ============================================================
def calculate_advanced_metrics(symbol: str, is_index: bool = False) -> dict:
    df = get_daily_kline(symbol, is_index=is_index, days=120)
    close, high, low, volume = df['close'], df['high'], df['low'], df['volume']
    latest_close = float(close.iloc[-1])

    ma5 = float(close.rolling(5).mean().iloc[-1])
    ma20 = float(close.rolling(20).mean().iloc[-1])
    std20 = float(close.rolling(20).std().iloc[-1])

    support_level = max(round(ma20 - 2 * std20, 2), float(low.tail(10).min()))
    buy_zone = f"{support_level:.2f} - {min(latest_close, support_level * 1.02):.2f}"
    resistance_level = max(round(ma20 + 2 * std20, 2), float(high.tail(20).max()))
    sell_zone = f"{max(latest_close, resistance_level * 0.98):.2f} - {resistance_level:.2f}"

    exp12, exp26 = close.ewm(span=12, adjust=False).mean(), close.ewm(span=26, adjust=False).mean()
    macd_status = "金叉" if (exp12 - exp26).iloc[-1] > ((exp12 - exp26).ewm(span=9, adjust=False).mean()).iloc[-1] else "死叉"
    try:
        vol_ratio = round(float(volume.iloc[-1] / volume.rolling(5).mean().iloc[-1]), 2)
    except:
        vol_ratio = 0.0

    df['tr'] = pd.concat([abs(high - low), abs(high - close.shift()), abs(low - close.shift())], axis=1).max(axis=1)
    atr = float(df['tr'].rolling(14).mean().iloc[-1])
    stop_loss = round(max(ma5 * 0.99, latest_close - 2 * atr), 2) if latest_close > ma5 else round(latest_close - 2 * atr, 2)
    take_profit = round(latest_close + 3 * atr, 2)

    gaps = []
    recent = df.tail(11).reset_index(drop=True)
    for i in range(1, len(recent)):
        if recent.loc[i, 'low'] > recent.loc[i - 1, 'high']:
            gaps.append(f"向上缺口 {recent.loc[i - 1, 'high']:.2f}~{recent.loc[i, 'low']:.2f}")
        elif recent.loc[i, 'high'] < recent.loc[i - 1, 'low']:
            gaps.append(f"向下缺口 {recent.loc[i, 'high']:.2f}~{recent.loc[i - 1, 'low']:.2f}")
    gap_text = "；".join(gaps[-1:]) if gaps else "无缺口"

    return {
        "代码": symbol, "最新价": latest_close, "MA5": round(ma5, 2), "MA20": round(ma20, 2),
        "买入观察区": buy_zone, "卖出目标区": sell_zone, "MACD": macd_status, "量比": vol_ratio,
        "MA5状态": "站稳MA5" if latest_close > ma5 else "跌破MA5",
        "止损位": f"{stop_loss:.2f}", "止盈位": f"{take_profit:.2f}",
        "支撑价": f"{support_level:.2f}", "缺口": gap_text, "df": df
    }

def tool_analyze_technical(symbol: str, is_index: bool = False) -> str:
    m = calculate_advanced_metrics(symbol, is_index)
    return (
        f"现价:{m['最新价']} | MA5状态:{m['MA5状态']} | 买入区:{m['买入观察区']} | "
        f"卖出区:{m['卖出目标区']} | 缺口:{m['缺口']} | 止损:{m['止损位']} | 止盈:{m['止盈位']}"
    )

def _normalize_spot_df(df: pd.DataFrame, source: str = "em") -> pd.DataFrame:
    df = df.copy()
    df = df.rename(columns={
        "symbol": "代码", "code": "代码",
        "name": "名称",
        "trade": "最新价", "price": "最新价", "最新价": "最新价",
        "changepercent": "涨跌幅", "pct_chg": "涨跌幅", "涨跌幅": "涨跌幅",
        "amount": "成交额", "成交额": "成交额",
        "量比": "量比",
    })

    if "代码" in df.columns:
        df["代码"] = (
            df["代码"].astype(str).str.strip()
            .str.replace(r"^(sh|sz|bj)", "", case=False, regex=True)
            .str.extract(r"(\d{6})")[0]
        )
    else:
        df["代码"] = np.nan

    if "名称" not in df.columns:
        df["名称"] = ""

    for c in ["最新价", "涨跌幅", "成交额", "量比"]:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["数据源"] = source
    return df

@st.cache_data(ttl=15, show_spinner=False)
def tool_auction_stocks() -> str:
    now = datetime.datetime.now()
    time_note = ""
    hm = now.strftime("%H:%M")
    if hm < "09:25":
        time_note = "⚠️ 当前未到9:25集合竞价结束时间，价格可能是盘前虚拟撮合价。\n"
    elif hm >= "09:30":
        time_note = "ℹ️ 当前已开盘，以下为基于最新价的日内介入区间（非纯9:25竞价价）。\n"

    spot = None
    source_used = ""

    for attempt in range(2):
        try:
            tmp = ak.stock_zh_a_spot_em()
            if tmp is not None and not tmp.empty:
                spot = _normalize_spot_df(tmp, source="eastmoney")
                source_used = "东财主接口"
                break
        except Exception:
            pass
        time.sleep(1.2)

    if spot is None or spot.empty:
        try:
            tmp = ak.stock_zh_a_spot()
            if tmp is not None and not tmp.empty:
                spot = _normalize_spot_df(tmp, source="sina")
                source_used = "新浪兜底接口"
        except Exception:
            pass

    if spot is None or spot.empty:
        return (
            "⚠️ 9:25全市场竞价接口拥堵（东财重试2次 + 新浪兜底均失败）。\n"
            "请等待 10~15 秒后再点一次竞价按钮，不要连续狂点。"
        )

    spot = spot.dropna(subset=["代码", "最新价", "涨跌幅"]).copy()
    spot = spot[~spot["名称"].astype(str).str.contains("ST|N|C|退", na=False)]
    spot = spot[
        (spot["涨跌幅"] >= 2.0) &
        (spot["涨跌幅"] <= 7.0) &
        (spot["最新价"] > 0) &
        (spot["成交额"].fillna(0) > 3e7)
    ]

    if spot.empty:
        return f"{time_note}⚠️ 当前没有符合 2%~7% 涨幅且成交额>3000万的竞价强势股（来源：{source_used}）。"

    top_5 = spot.sort_values(by="成交额", ascending=False).head(5)

    result = (
        f"{time_note}🔥 【集合竞价最强 5 票（以竞价价为锚点）】\n"
        f"⏱️ 抓取时间：{now.strftime('%H:%M:%S')} | 数据源：{source_used}\n"
    )

    for i, (_, row) in enumerate(top_5.iterrows()):
        code = str(row["代码"]).zfill(6)
        name = str(row.get("名称", "")).strip()
        p0 = float(row["最新价"])
        pct = float(row["涨跌幅"])
        turnover = float(row["成交额"]) / 1e8
        vol_ratio = row.get("量比", np.nan)

        atr_pct = 0.025
        try:
            hist = get_daily_kline(code, is_index=False, days=30)
            if hist is not None and len(hist) >= 5:
                today_str = datetime.date.today().strftime("%Y-%m-%d")
                hist_calc = hist[hist["date"].astype(str) < today_str] if "date" in hist.columns else hist
                if len(hist_calc) < 5:
                    hist_calc = hist
                h, l, c = hist_calc["high"].astype(float), hist_calc["low"].astype(float), hist_calc["close"].astype(float)
                tr = pd.concat([(h - l), (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
                atr = float(tr.tail(14).mean())
                prev_close = float(c.iloc[-1])
                if prev_close > 0 and not np.isnan(atr):
                    atr_pct = atr / prev_close
        except Exception:
            pass
        atr_pct = float(np.clip(atr_pct, 0.012, 0.06))

        b = float(np.clip(0.5 * atr_pct, 0.008, 0.025))
        core_low = round(p0 * (1 - 0.5 * b), 2)
        core_high = round(p0 * (1 + 0.5 * b), 2)
        pullback_low = round(p0 * (1 - b), 2)
        pullback_high = round(p0 * (1 + 0.003), 2)
        confirm_low = round(p0 * (1 + 0.003), 2)
        confirm_high = round(p0 * (1 + b), 2)
        stop_loss = round(p0 * (1 - max(0.03, 1.2 * atr_pct)), 2)
        tp1 = round(p0 * 1.05, 2)
        tp2 = round(p0 * 1.08, 2)

        industry = "未知"
        try:
            info = ak.stock_individual_info_em(symbol=code)
            val = info[info["item"] == "行业"]["value"].values
            if len(val) > 0:
                industry = str(val[0])
        except Exception:
            pass

        vr_str = f"{vol_ratio:.2f}" if pd.notna(vol_ratio) else "N/A(备用源)"
        result += (
            f"\n▶ [{i+1}] {name}({code}) | 竞价价:{p0:.2f} | 涨幅:{pct:.2f}% | 行业:{industry}\n"
            f"   量比:{vr_str} | 竞价额:{turnover:.2f}亿 | 历史ATR%:{atr_pct*100:.1f}%\n"
            f"   🎯 核心介入区: {core_low:.2f} ~ {core_high:.2f}\n"
            f"   ↙️ 回踩承接区: {pullback_low:.2f} ~ {pullback_high:.2f} | ↗️ 突破确认区: {confirm_low:.2f} ~ {confirm_high:.2f}\n"
            f"   🛑 竞价锚定止损: {stop_loss:.2f} | 🎯 短线目标: {tp1:.2f} / {tp2:.2f}\n"
            f"   ⚠️ 纪律: 若开盘跌破竞价价且分时均价压制不收回，放弃；不要等昨日MA5。\n"
        )

    return result

# ============================================================
# 4. 工具注册
# ============================================================
tools_schema = [
    {
        "type": "function",
        "function": {
            "name": "tool_analyze_technical",
            "description": "获取当前个股技术面、买卖区间、MACD、量比、止损止盈。",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string"},
                    "is_index": {"type": "boolean"}
                },
                "required": ["symbol"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "tool_check_risks",
            "description": "查询个股最新公告排雷。",
            "parameters": {
                "type": "object",
                "properties": {"symbol": {"type": "string"}},
                "required": ["symbol"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "tool_auction_stocks",
            "description": "获取今日集合竞价最强势的5只股票，并给出竞价锚定区间。",
            "parameters": {"type": "object", "properties": {}}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_skill",
            "description": "读取某个技能的完整操作手册/SOP。仅当索引中的技能适用于当前问题时调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "技能名称，如 auction_gold_mining"},
                    "section": {"type": "string", "description": "可选，只读取某一节"}
                },
                "required": ["name"]
            }
        }
    }
]

tool_map = {
    "tool_analyze_technical": tool_analyze_technical,
    "tool_check_risks": tool_check_risks,
    "tool_auction_stocks": tool_auction_stocks,
    "read_skill": read_skill
}

# ============================================================
# 5. UI 布局
# ============================================================
st.set_page_config(page_title="AI 股票投研工作站", layout="wide")
st.markdown("<h2 style='text-align: center;'>📈 散户全能作战指挥中心</h2>", unsafe_allow_html=True)

if "total_tokens" not in st.session_state:
    st.session_state.total_tokens = 0

INDEX_DICT = {"上证指数": "000001", "深证成指": "399001", "创业板指": "399006", "沪深300": "000300"}

with st.sidebar:
    st.header("🎯 看盘设置")
    mode = st.radio("分析对象", ["个股", "大盘指数"])
    if mode == "大盘指数":
        selected_name = st.selectbox("选择指数", list(INDEX_DICT.keys()))
        chart_symbol = INDEX_DICT[selected_name]
        is_index = True
    else:
        chart_symbol = st.text_input("输入个股代码 (如 600519)", value="600519")
        is_index = False

    st.markdown("---")
    st.header("🐉 自选监控")
    my_focus_str = ""
    if os.path.exists("my_focus.txt"):
        try:
            with open("my_focus.txt", "r", encoding="utf-8") as f:
                raw_content = f.read()
                clean_content = raw_content.replace("\n", ",").replace("，", ",")
                codes = [c.strip() for c in clean_content.split(",") if c.strip()]
                my_focus_str = ",".join(codes)
            st.success("✅ 已成功加载自选股")
            st.caption(f"当前关注: {my_focus_str}")
        except Exception as e:
            st.error(f"读取失败: {e}")
    else:
        st.warning("⚠️ 未找到 my_focus.txt，右侧龙虎榜无法工作。")

    st.markdown("---")
    if st.button("🔄 强制刷新数据 (必点)", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    api_key = st.text_input("DeepSeek API Key", type="password")

    st.markdown("---")
    st.subheader("📝 我的交易笔记")
    if os.path.exists("my_notes.txt"):
        with open("my_notes.txt", "r", encoding="utf-8") as f:
            st.info(f.read())
    else:
        st.warning("未找到 my_notes.txt（已内置 skills/private_discipline.md 模板）")

    st.markdown("---")
    st.caption(f"💸 本次会话消耗: {st.session_state.total_tokens} Tokens")
    st.caption(f"预估费用: 约 {st.session_state.total_tokens * 0.0000015:.4f} 元")

col_main, col_right = st.columns([1.5, 1])

# ----------------- 右侧：数据面板 + AI -----------------
with col_right:
    st.subheader("🔥 今日连板掘金")
    lianban_df = tool_find_hot_limit_up()
    if not lianban_df.empty:
        st.dataframe(lianban_df, use_container_width=True, hide_index=True)
    else:
        st.info("今日暂无 2 板及以上数据。")

    st.subheader("🐉 自选股龙虎榜")
    lhb_df = get_watchlist_lhb(my_focus_str)
    if not lhb_df.empty:
        st.warning("🚨 你的自选股今日上榜！")
        st.dataframe(lhb_df, use_container_width=True, hide_index=True)
    else:
        st.success("✅ 你的自选股近期未触发龙虎榜。")

    st.subheader("💬 AI 智能投资参谋")

    c1, c2 = st.columns(2)
    if c1.button("主力吸筹还是出货？", use_container_width=True):
        st.session_state.quick_prompt = (
            f"请先调用 read_skill 读取 distribution_or_accumulation 技能，"
            f"然后结合当前 {chart_symbol} 的K线、量比、MACD，判断主力是吸筹还是出货。"
        )
    if c2.button("排雷：查最新公告", use_container_width=True):
        st.session_state.quick_prompt = (
            f"请先调用 read_skill 读取 announcement_risk_scan 技能，"
            f"然后调用 tool_check_risks 查询 {chart_symbol} 今日公告并排查利空。"
        )

    c3, c4 = st.columns(2)
    if c3.button("🔥 9:25竞价掘金 Top5", use_container_width=True):
        st.session_state.quick_prompt = (
            "请先调用 read_skill 读取 auction_gold_mining 技能，"
            "然后调用 tool_auction_stocks 筛选竞价最强5票，严格按技能要求输出竞价价、核心介入区、回踩承接区、突破确认区、竞价锚定止损、短线目标。"
        )
    if c4.button("今天适合建仓吗？", use_container_width=True):
        st.session_state.quick_prompt = (
            f"请结合当前 {chart_symbol} 的买卖观察区、MACD和量比判断是否适合建仓；"
            "如需纪律审查，请先调用 read_skill 读取 private_discipline 技能。"
        )

    if st.button("🚨 私人雷达：结合我的纪律排雷", use_container_width=True, type="primary"):
        try:
            m_temp = calculate_advanced_metrics(chart_symbol, is_index)
            st.session_state.quick_prompt = (
                "请先调用 read_skill 读取 private_discipline 技能，结合我的私人纪律审查当前指标："
                f"现价:{m_temp['最新价']}, MA5状态:{m_temp['MA5状态']}, 量比:{m_temp['量比']}, "
                f"MACD:{m_temp['MACD']}, 止损位:{m_temp['止损位']}。"
                "现在是否触发止损线？用最严厉的话警告我是否应立刻离场。"
            )
        except:
            st.session_state.quick_prompt = (
                "请先调用 read_skill 读取 private_discipline 技能，然后结合我的私人纪律评估当前风险。"
            )

    if "messages" not in st.session_state:
        st.session_state.messages = []
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    prompt = st.chat_input("输入你想问的问题...")
    if "quick_prompt" in st.session_state and st.session_state.quick_prompt:
        prompt = st.session_state.quick_prompt
        st.session_state.quick_prompt = None

    if prompt:
        if not api_key:
            st.warning("⚠️ 请先填入 API Key")
        else:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

            # 常驻提示词瘦身：身份 + 红线 + 技能索引
            sys_prompt = f"""你是一个顶级A股短线游资交易员，也是我的私人交易教练。
必须严格基于工具返回的数据分析，回答要极度简练、犀利。严禁编造数据；拿不到数据就如实说拿不到。

【核心红线】
1. 竞价/日内推荐必须基于竞价锚定区间，严禁用昨日MA5、布林下轨冒充买入区间。
2. 涉及个股判断必须调用工具，不得仅凭记忆回答。
3. 若盘面违反我的私人纪律，必须严厉警告。

【当前看盘对象】
symbol={chart_symbol}, is_index={is_index}

{SKILL_INDEX}

遇到具体战法/排雷/纪律审查时，先调用 read_skill 读取对应手册，再严格按手册步骤和输出格式执行。
"""
            messages = [{"role": "system", "content": sys_prompt}] + st.session_state.messages

            with st.chat_message("assistant"):
                with st.spinner("游资大脑思考中..."):
                    for step in range(5):
                        response = client.chat.completions.create(
                            model="deepseek-chat",
                            messages=messages,
                            tools=tools_schema
                        )
                        msg_obj = response.choices[0].message
                        messages.append(msg_obj)

                        if hasattr(response, 'usage') and response.usage:
                            st.session_state.total_tokens += (
                                response.usage.prompt_tokens + response.usage.completion_tokens
                            )

                        if not msg_obj.tool_calls:
                            st.markdown(msg_obj.content)
                            st.session_state.messages.append({"role": "assistant", "content": msg_obj.content})
                            break

                        for tc in msg_obj.tool_calls:
                            fn_name = tc.function.name
                            args = json.loads(tc.function.arguments)

                            # 个股技术面工具自动补齐当前 symbol
                            if fn_name == "tool_analyze_technical":
                                args["symbol"] = chart_symbol
                                args["is_index"] = is_index

                            with st.expander(f"🔧 调用 `{fn_name}`", expanded=True):
                                res = tool_map[fn_name](**args)
                                st.write(f"结果: {res}")

                            messages.append({"role": "tool", "tool_call_id": tc.id, "content": res})

# ----------------- 左侧：专业图表 -----------------
with col_main:
    try:
        m = calculate_advanced_metrics(chart_symbol, is_index)
        df_k = m["df"].tail(40)

        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.7, 0.3])

        fig.add_trace(go.Candlestick(
            x=df_k['date'], open=df_k['open'], high=df_k['high'], low=df_k['low'], close=df_k['close'],
            increasing_line_color='#FF4B4B', decreasing_line_color='#00CC96', name='K线'
        ), row=1, col=1)

        fig.add_trace(go.Scatter(x=df_k['date'], y=df_k['close'].rolling(5).mean(), name='MA5', line=dict(color='red', width=1.5)), row=1, col=1)
        fig.add_trace(go.Scatter(x=df_k['date'], y=df_k['close'].rolling(10).mean(), name='MA10', line=dict(color='orange', width=1)), row=1, col=1)
        fig.add_trace(go.Scatter(x=df_k['date'], y=df_k['close'].rolling(20).mean(), name='MA20', line=dict(color='purple', width=1)), row=1, col=1)

        colors = ['#FF4B4B' if c >= o else '#00CC96' for c, o in zip(df_k['close'], df_k['open'])]
        fig.add_trace(go.Bar(x=df_k['date'], y=df_k['volume'], marker_color=colors, marker_line_width=0, name='成交量'), row=2, col=1)
        fig.add_trace(go.Scatter(x=df_k['date'], y=df_k['volume'].rolling(5).mean(), name='5日均量', line=dict(color='#FFD700', width=1.5, dash='dot')), row=2, col=1)

        fig.update_layout(
            xaxis_rangeslider_visible=False, height=550,
            template="plotly_dark",
            margin=dict(l=10, r=10, t=10, b=10),
            yaxis2=dict(autorange=True, showgrid=False, title="成交量"),
            bargap=0.1,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )

        fig.update_xaxes(type='date', tickformat="%m-%d", dtick="D1", tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### 🎯 智能诊断面板")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("最新价(盘中)", f"{m['最新价']:.2f}", m['MA5状态'])
        c2.metric("🟢 买入区", m['买入观察区'])
        c3.metric("🔴 卖出区", m['卖出目标区'])
        c4.metric("MACD / 量比", f"{m['MACD']} / {m['量比']}")

        c5, c6, c7, c8 = st.columns(4)
        c5.metric("🛑 动态止损", m['止损位'], delta_color="inverse")
        c6.metric("🎯 动态止盈", m['止盈位'])
        c7.metric("📊 支撑价", m['支撑价'])
        c8.metric("🚨 实时缺口", m['缺口'])

    except Exception as e:
        st.error(f"⚠️ {e}")