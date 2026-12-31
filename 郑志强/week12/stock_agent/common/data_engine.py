import datetime
import time
import pandas as pd
import numpy as np
import akshare as ak
import requests
import streamlit as st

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
    except Exception:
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
        except Exception:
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


def normalize_spot_df(df: pd.DataFrame, source: str = "em") -> pd.DataFrame:
    """统一东财/新浪全市场快照字段"""
    df = df.copy()
    df = df.rename(columns={
        "symbol": "代码", "code": "代码",
        "name": "名称",
        "trade": "最新价", "price": "最新价", "最新价": "最新价",
        "changepercent": "涨跌幅", "pct_chg": "涨跌幅", "涨跌幅": "涨跌幅",
        "amount": "成交额", "成交额": "成交额",
        "turnover": "换手率", "换手率": "换手率",
        "量比": "量比",
        "今开": "今开",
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

    for c in ["最新价", "涨跌幅", "成交额", "量比", "换手率", "今开"]:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["数据源"] = source
    return df


def get_spot_df_with_retry():
    """统一全市场快照：东财重试2次 + 新浪兜底"""
    for attempt in range(2):
        try:
            tmp = ak.stock_zh_a_spot_em()
            if tmp is not None and not tmp.empty:
                return normalize_spot_df(tmp, source="eastmoney"), "东财主接口"
        except Exception:
            pass
        time.sleep(1.2)

    try:
        tmp = ak.stock_zh_a_spot()
        if tmp is not None and not tmp.empty:
            return normalize_spot_df(tmp, source="sina"), "新浪兜底接口"
    except Exception:
        pass

    return None, ""