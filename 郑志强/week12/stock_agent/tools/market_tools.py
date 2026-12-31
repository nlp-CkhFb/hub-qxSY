import datetime
import time
import pandas as pd
import numpy as np
import akshare as ak
import streamlit as st
from common.data_engine import get_daily_kline, get_spot_df_with_retry
from common.metrics import calculate_advanced_metrics
from common.utils import get_prev_trade_date


@st.cache_data(ttl=15, show_spinner=False)
def tool_auction_stocks() -> str:
    now = datetime.datetime.now()
    time_note = ""
    hm = now.strftime("%H:%M")
    if hm < "09:25":
        time_note = "⚠️ 当前未到9:25集合竞价结束时间，价格可能是盘前虚拟撮合价。\n"
    elif hm >= "09:30":
        time_note = "ℹ️ 当前已开盘，以下为基于最新价的日内介入区间（非纯9:25竞价价）。\n"

    spot, source_used = get_spot_df_with_retry()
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


@st.cache_data(ttl=120, show_spinner=False)
def tool_market_review() -> str:
    try:
        now = datetime.datetime.now()
        result = f"⏱️ 大盘复盘数据 {now.strftime('%Y-%m-%d %H:%M:%S')}\n"

        for name, code in [("上证指数", "000001"), ("创业板指", "399006"), ("沪深300", "000300")]:
            try:
                df = get_daily_kline(code, is_index=True, days=30)
                c = df["close"].astype(float)
                v = df["volume"].astype(float)
                latest = float(c.iloc[-1])
                prev = float(c.iloc[-2]) if len(c) >= 2 else latest
                pct = (latest / prev - 1) * 100 if prev else 0
                ma5 = float(c.rolling(5).mean().iloc[-1])
                ma20 = float(c.rolling(20).mean().iloc[-1]) if len(c) >= 20 else ma5
                vol_ma5 = float(v.rolling(5).mean().iloc[-1]) if len(v) >= 5 else float(v.iloc[-1])
                vol_state = "放量" if v.iloc[-1] > vol_ma5 * 1.1 else ("缩量" if v.iloc[-1] < vol_ma5 * 0.9 else "平量")
                pos = "站上MA5" if latest > ma5 else "跌破MA5"
                pos20 = "站上MA20" if latest > ma20 else "跌破MA20"
                result += (
                    f"\n▶ {name}({code})：收盘 {latest:.2f}，涨跌 {pct:.2f}%，{pos}/{pos20}，"
                    f"量能对比5日均量：{vol_state}（今量/5日均量={v.iloc[-1]/vol_ma5:.2f}）\n"
                )
            except Exception as e:
                result += f"\n▶ {name} 获取失败: {e}\n"

        spot, source_used = get_spot_df_with_retry()
        if spot is not None and not spot.empty:
            pct_col = pd.to_numeric(spot["涨跌幅"], errors="coerce")
            up = int((pct_col > 0).sum())
            down = int((pct_col < 0).sum())
            flat = int((pct_col == 0).sum())
            amount = float(pd.to_numeric(spot["成交额"], errors="coerce").fillna(0).sum()) / 1e8
            result += f"\n▶ 全市场：上涨 {up} 家，下跌 {down} 家，平盘 {flat} 家，两市成交额约 {amount:.1f} 亿（来源：{source_used}）\n"

        today_str = datetime.date.today().strftime("%Y%m%d")
        zt = None
        try:
            zt = ak.stock_zt_pool_em(date=today_str)
            if zt is not None and not zt.empty:
                max_lb = int(pd.to_numeric(zt["连板数"], errors="coerce").max())
                lb2 = int((pd.to_numeric(zt["连板数"], errors="coerce") >= 2).sum())
                ind_top = zt["所属行业"].value_counts().head(5).to_dict() if "所属行业" in zt.columns else {}
                result += f"\n▶ 涨停池：涨停 {len(zt)} 家，最高 {max_lb} 板，2板及以上 {lb2} 家\n"
                if ind_top:
                    result += "▶ 涨停集中行业：" + ", ".join([f"{k}({v})" for k, v in ind_top.items()]) + "\n"
            else:
                result += "\n▶ 涨停池：暂无数据（可能未开盘/非交易日）\n"
        except Exception:
            result += "\n▶ 涨停池获取失败\n"

        try:
            prev_d = get_prev_trade_date()
            zt_prev = ak.stock_zt_pool_em(date=prev_d.strftime("%Y%m%d"))
            if zt is not None and not zt.empty and zt_prev is not None and not zt_prev.empty:
                prev_count = len(zt_prev)
                promote = int((pd.to_numeric(zt["连板数"], errors="coerce") >= 2).sum())
                rate = promote / prev_count * 100 if prev_count else 0
                result += f"\n▶ 晋级率：昨日涨停 {prev_count} 家，今日晋级(连板≥2) {promote} 家，晋级率约 {rate:.1f}%\n"
        except Exception:
            pass

        try:
            concept = ak.stock_board_concept_name_em().sort_values(by="涨跌幅", ascending=False).head(5)
            tops = [f"{r['板块名称']}({r['涨跌幅']}%)" for _, r in concept.iterrows()]
            result += "\n▶ 领涨概念：" + ", ".join(tops) + "\n"
        except Exception:
            pass

        result += (
            "\n⚠️ 说明：以上是情景分析依据，不是确定性预测。"
            "次日走势需结合开盘竞价、量能、涨跌家数、消息面动态修正。\n"
        )
        return result
    except Exception as e:
        return f"大盘复盘失败: {e}"


@st.cache_data(ttl=60, show_spinner=False)
def tool_tail_market_scan() -> str:
    now = datetime.datetime.now()
    hm = now.strftime("%H:%M")
    note = ""
    if hm < "14:25":
        note = "⚠️ 当前未到14:30尾盘窗口，以下为实时预演，仅观察。\n"

    try:
        spot, source_used = get_spot_df_with_retry()
        if spot is None or spot.empty:
            return f"{note}⚠️ 尾盘全市场接口拥堵（东财重试2次+新浪兜底均失败），请等10~15秒再试，禁止编造候选。"

        spot = spot.copy()
        spot = spot.dropna(subset=["代码", "最新价", "涨跌幅"])
        spot = spot[~spot["名称"].astype(str).str.contains("ST|N|C|退", na=False)]

        cond = (
            (spot["涨跌幅"] >= 3.0) &
            (spot["涨跌幅"] <= 6.5) &
            (spot["最新价"] > 0) &
            (spot["成交额"].fillna(0) >= 1e8)
        )
        if "量比" in spot.columns and spot["量比"].notna().any():
            cond &= (spot["量比"] >= 1.2) & (spot["量比"] <= 4.0)
        if "换手率" in spot.columns and spot["换手率"].notna().any():
            cond &= (spot["换手率"] >= 3.0) & (spot["换手率"] <= 15.0)

        sort_col = "量比" if ("量比" in spot.columns and spot["量比"].notna().any()) else "成交额"
        cand = spot[cond].sort_values(by=sort_col, ascending=False).head(8)

        if cand.empty:
            return f"{note}⚠️ 当前没有符合尾盘条件的候选票（来源：{source_used}）。"

        result = f"{note}🌇 【尾盘观察候选】（非买入建议，仅供复盘）\n⏱️ {now.strftime('%H:%M:%S')} | 数据源：{source_used}\n"
        for i, (_, row) in enumerate(cand.head(5).iterrows()):
            code = str(row["代码"]).zfill(6)
            name = str(row["名称"])
            price = float(row["最新价"])
            pct = float(row["涨跌幅"])
            vr = row.get("量比", np.nan)
            to = float(row.get("成交额", 0)) / 1e8
            tr = row.get("换手率", np.nan)

            try:
                m = calculate_advanced_metrics(code, is_index=False)
                ma5_ok = m["最新价"] > float(m["MA5"])
                macd = m["MACD"]
                stop = m["止损位"]
                tp = m["止盈位"]
            except Exception:
                ma5_ok, macd, stop, tp = False, "未知", "-", "-"

            result += (
                f"\n▶ [{i+1}] {name}({code}) 现价:{price:.2f} 涨幅:{pct:.2f}% "
                f"量比:{vr if pd.notna(vr) else 'N/A'} 成交额:{to:.2f}亿 换手:{tr if pd.notna(tr) else 'N/A'}\n"
                f"   站上MA5:{ma5_ok} | MACD:{macd} | 止损参考:{stop} | 止盈参考:{tp}\n"
                f"   ⚠️ 尾盘只做强主线、不追高；次日低开不接飞刀。\n"
            )
        return result
    except Exception as e:
        return f"尾盘扫描失败: {e}"


@st.cache_data(ttl=120, show_spinner=False)
def tool_ladder_and_weak_to_strong() -> str:
    try:
        today_str = datetime.date.today().strftime("%Y%m%d")
        result = "🔥 【连板梯队与情绪观察】\n"

        zt_today = ak.stock_zt_pool_em(date=today_str)
        if zt_today is None or zt_today.empty:
            return "今日暂无涨停池数据（未开盘/非交易日）。"

        zt_today = zt_today.copy()
        zt_today["连板数"] = pd.to_numeric(zt_today["连板数"], errors="coerce").fillna(1).astype(int)
        ladder = zt_today.groupby("连板数").size().sort_index(ascending=False).to_dict()
        result += "▶ 今日梯队：" + ", ".join([f"{k}板:{v}家" for k, v in ladder.items()]) + "\n"

        top_row = zt_today.sort_values("连板数", ascending=False).iloc[0]
        result += f"▶ 最高标：{top_row['名称']}({top_row['代码']}) {top_row['连板数']}板，行业:{top_row.get('所属行业','未知')}\n"

        if "所属行业" in zt_today.columns:
            ind = zt_today["所属行业"].value_counts().head(5)
            result += "▶ 涨停集中板块：" + ", ".join([f"{k}({v})" for k, v in ind.items()]) + "\n"

        zt_prev = None
        try:
            prev_d = get_prev_trade_date()
            zt_prev = ak.stock_zt_pool_em(date=prev_d.strftime("%Y%m%d"))
            if zt_prev is not None and not zt_prev.empty:
                prev_count = len(zt_prev)
                promote = int((zt_today["连板数"] >= 2).sum())
                rate = promote / prev_count * 100 if prev_count else 0
                result += f"▶ 晋级率：昨日涨停 {prev_count}，今日连板≥2 {promote}，约 {rate:.1f}%\n"
                result += "▶ 情绪判断参考：晋级率<25%偏退潮；25%-45%分歧；>45%偏强（仅参考）\n"
            else:
                result += "▶ 昨日涨停池暂无数据，无法算晋级率。\n"
        except Exception:
            result += "▶ 晋级率计算失败。\n"

        try:
            if zt_prev is not None and not zt_prev.empty and "连板数" in zt_prev.columns:
                zt_prev["连板数"] = pd.to_numeric(zt_prev["连板数"], errors="coerce").fillna(1).astype(int)
                lb2_prev = zt_prev[zt_prev["连板数"] >= 2][["代码", "名称", "连板数"]]
                if not lb2_prev.empty:
                    spot, source_used = get_spot_df_with_retry()
                    if spot is not None and not spot.empty:
                        spot = spot.copy()
                        spot["代码"] = spot["代码"].astype(str).str.zfill(6)
                        m = spot.merge(lb2_prev, on="代码", how="inner", suffixes=("", "_prev"))
                        if not m.empty and "今开" in m.columns and m["今开"].notna().any():
                            m["转强"] = (m["涨跌幅"] > 0) & (m["最新价"] >= m["今开"])
                            strong = m[m["转强"]].sort_values("涨跌幅", ascending=False).head(5)
                            if not strong.empty:
                                result += f"\n▶ 二板及以上弱转强观察（仅观察，严禁重仓接力，来源：{source_used}）：\n"
                                for _, r in strong.iterrows():
                                    result += f"- {r['名称']}({r['代码']}) 昨{r['连板数_prev']}板 今涨{r['涨跌幅']:.2f}%\n"
                            else:
                                result += "\n▶ 暂无二板以上弱转强标的。\n"
                        else:
                            result += "\n▶ 备用源缺少今开字段，暂不计算弱转强。\n"
        except Exception:
            pass

        result += "\n⚠️ 连板/弱转强是高风险区，新手只做模拟和观察，不要重仓打板。"
        return result
    except Exception as e:
        return f"连板梯队扫描失败: {e}"