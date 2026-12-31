import pandas as pd
from common.data_engine import get_daily_kline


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
    except Exception:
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