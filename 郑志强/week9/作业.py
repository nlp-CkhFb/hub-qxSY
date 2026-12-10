import streamlit as st
import json
import os
import time
import datetime
import pandas as pd
import numpy as np
import akshare as ak
import requests
import torch
import torch.nn.functional as F
from transformers import BertTokenizer
import sys
from openai import OpenAI
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from streamlit_autorefresh import st_autorefresh

os.environ["http_proxy"] = ""
os.environ["https_proxy"] = ""

# ============================================================
# 0. 找回你的 Week 8 匹配模型 (Bi-Encoder + Cross-Encoder)
# ============================================================
# ⚠️ 把这里的路径改成你本地真实的路径
sys.path.insert(0, r"D:\VScode\MyCode\week8\code")
try:
    from common.model import build_biencoder, build_crossencoder
except ImportError:
    pass

BI_MODEL_PATH = r"D:\VScode\MyCode\bert-base-chinese"
BI_CKPT_PATH = r"D:\VScode\MyCode\week8\code\outputs\checkpoints\biencoder_cosine_best.pt"
CROSS_MODEL_PATH = r"D:\VScode\MyCode\bert-base-chinese"
CROSS_CKPT_PATH = r"D:\VScode\MyCode\week8\code\outputs\checkpoints\crossencoder_balance_best.pt"

@st.cache_resource(show_spinner=False)
def load_match_models():
    """加载本地模型（仅加载一次）"""
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = BertTokenizer.from_pretrained(BI_MODEL_PATH)
        
        bi_model = build_biencoder(bert_path=BI_MODEL_PATH, pool="mean", num_hidden_layers=4).to(device)
        bi_model.load_state_dict(torch.load(BI_CKPT_PATH, map_location=device, weights_only=False)["state_dict"])
        bi_model.eval()
        
        cross_model = build_crossencoder(bert_path=CROSS_MODEL_PATH, num_hidden_layers=4).to(device)
        cross_model.load_state_dict(torch.load(CROSS_CKPT_PATH, map_location=device, weights_only=False)["state_dict"])
        cross_model.eval()
        return bi_model, cross_model, tokenizer, device
    except Exception as e:
        print(f"模型加载失败: {e}")
        return None, None, None, None

# ============================================================
# 1. 核心数据引擎
# ============================================================
@st.cache_data(ttl=1800, show_spinner=False)
def get_daily_kline(symbol: str, is_index: bool = False, days: int = 120) -> pd.DataFrame:
    try:
        if is_index: df = ak.stock_zh_index_daily(symbol=symbol)
        else: df = ak.stock_zh_a_hist(symbol=symbol, period="daily", adjust="qfq")
        df = df.rename(columns={"日期": "date", "开盘": "open", "收盘": "close", "最高": "high", "最低": "low", "成交量": "volume"})
        if 'date' not in df.columns: df['date'] = pd.date_range(end=pd.Timestamp.today(), periods=len(df))
        for col in ['open', 'high', 'low', 'close']: df[col] = df[col].astype(float)
        return df.tail(days).reset_index(drop=True)
    except Exception:
        qq_code = symbol if is_index else (f"sh{symbol}" if symbol.startswith('6') else f"sz{symbol}")
        url = f"http://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={qq_code},day,,,{days},qfq"
        data = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10).json()
        kline_data = data["data"][qq_code]["qfqday"]
        df = pd.DataFrame(kline_data, columns=["date", "open", "close", "high", "low", "volume"])
        for col in ['open', 'high', 'low', 'close']: df[col] = df[col].astype(float)
        return df.tail(days).reset_index(drop=True)

@st.cache_data(ttl=60, show_spinner=False)
def get_intraday_data(symbol: str) -> pd.DataFrame:
    try:
        df = ak.stock_zh_a_hist_min_em(symbol=symbol, period="1", adjust="")
        df = df.rename(columns={"时间": "datetime", "收盘": "close", "成交量": "volume"})
        df['datetime'] = pd.to_datetime(df['datetime'])
        today = pd.Timestamp.today().strftime('%Y-%m-%d')
        df_today = df[df['datetime'].dt.strftime('%Y-%m-%d') == today].copy()
        for col in ['close', 'volume']: df_today[col] = df_today[col].astype(float)
        df_today['均价'] = (df_today['close'] * df_today['volume']).cumsum() / df_today['volume'].cumsum()
        return df_today.reset_index(drop=True)
    except Exception:
        return pd.DataFrame()

# ============================================================
# 2. 市场宏观数据 (修复版)
# ============================================================
@st.cache_data(ttl=300, show_spinner=False)
def get_market_sentiment():
    try:
        spot = ak.stock_zh_a_spot_em()
        up_count = len(spot[spot['涨跌幅'] > 0])
        down_count = len(spot[spot['涨跌幅'] < 0])
        limit_up = len(spot[spot['涨跌幅'] >= 9.9])
        return {"up": up_count, "down": down_count, "limit_up": limit_up}
    except: return {"up": 0, "down": 0, "limit_up": 0}

@st.cache_data(ttl=600, show_spinner=False)
def get_hot_sectors():
    try:
        # 直接取概念板块排行，不循环调成分股接口（防止被封）
        df = ak.stock_board_concept_name_em().sort_values(by="涨跌幅", ascending=False).head(10)
        res = []
        for _, row in df.iterrows():
            res.append({
                "热门概念": row['板块名称'],
                "涨幅": f"{row['涨跌幅']}%",
                "领涨个股": row.get('领涨股票', '未知')
            })
        return pd.DataFrame(res)
    except: return pd.DataFrame()

@st.cache_data(ttl=600, show_spinner=False)
def get_lhb_data():
    try:
        today = datetime.date.today()
        start = (today - datetime.timedelta(days=7)).strftime("%Y%m%d")
        end = today.strftime("%Y%m%d")
        df = ak.stock_lhb_detail_em(start_date=start, end_date=end)
        if df is not None and not df.empty:
            latest_date = df['上榜日'].max()
            result = df[df['上榜日'] == latest_date].head(15)[['代码', '名称', '解读', '上榜原因']]
            result.columns = ['代码', '名称', '资金净买解读', '上榜原因']
            return result
        return pd.DataFrame()
    except: return pd.DataFrame()

# ============================================================
# 3. 技术指标与 AI 工具注册
# ============================================================
def calculate_technical_metrics(symbol: str, is_index: bool = False) -> dict:
    df = get_daily_kline(symbol, is_index=is_index, days=120)
    close, high, low, volume = df['close'], df['high'], df['low'], df['volume']
    latest_close = float(close.iloc[-1])
    ma5 = float(close.rolling(5).mean().iloc[-1])
    ma20 = float(close.rolling(20).mean().iloc[-1])
    
    exp12 = close.ewm(span=12, adjust=False).mean()
    exp26 = close.ewm(span=26, adjust=False).mean()
    macd_dif, macd_dea = exp12 - exp26, (exp12 - exp26).ewm(span=9, adjust=False).mean()
    macd_status = "金叉" if macd_dif.iloc[-1] > macd_dea.iloc[-1] else "死叉"
    
    vol_ratio = round(float(volume.iloc[-1] / volume.rolling(5).mean().iloc[-1]), 2)
    df['tr'] = pd.concat([abs(high-low), abs(high-close.shift()), abs(low-close.shift())], axis=1).max(axis=1)
    atr = float(df['tr'].rolling(14).mean().iloc[-1])
    stop_loss = round(max(ma5 * 0.99, latest_close - 2 * atr), 2) if latest_close > ma5 else round(latest_close - 2 * atr, 2)
    take_profit = round(latest_close + 3 * atr, 2)
    
    return {"代码": symbol, "最新价": latest_close, "MA5": round(ma5, 2), "MACD": macd_status, 
            "量比": vol_ratio, "止损位": stop_loss, "止盈位": take_profit, "df": df}

def tool_analyze_technical(symbol: str) -> str:
    m = calculate_technical_metrics(symbol)
    return f"最新价:{m['最新价']} | MA5:{m['MA5']} | MACD:{m['MACD']} | 量比:{m['量比']} | 止损位:{m['止损位']}"

# 🌟 找回的 BiEncoder 匹配工具
def tool_match_historical_impact(event_description: str) -> str:
    bi_model, cross_model, tokenizer, device = load_match_models()
    if bi_model is None: return "本地匹配模型未加载，请检查路径。"

    history_db = [
        "某公司发布股份回购公告，拟回购金额不超过30亿元",
        "公司股东计划减持不超过总股本2%的股份",
        "公司中标大型算力中心项目，金额约50亿元",
        "公司发布业绩预告，净利润同比增长超过100%"
    ]
    
    # 粗排（Bi-Encoder）
    enc_q = tokenizer(event_description, max_length=64, truncation=True, padding="max_length", return_tensors="pt")
    with torch.no_grad():
        q_emb = bi_model.encode(input_ids=enc_q["input_ids"].to(device), attention_mask=enc_q["attention_mask"].to(device), token_type_ids=enc_q["token_type_ids"].to(device))
        
    best_doc, best_score = None, -1
    # 精排（Cross-Encoder）
    for doc in history_db:
        cross_enc = tokenizer(event_description, doc, max_length=128, truncation=True, padding="max_length", return_tensors="pt")
        with torch.no_grad():
            logits = cross_model(input_ids=cross_enc["input_ids"].to(device), attention_mask=cross_enc["attention_mask"].to(device), token_type_ids=cross_enc["token_type_ids"].to(device))
            prob = F.softmax(logits, dim=-1)[0, 1].item()
            if prob > best_score: best_score, best_doc = prob, doc
    return f"匹配历史事件：{best_doc} (置信度: {best_score:.3f})"

tools_schema = [
    {"type": "function", "function": {"name": "tool_analyze_technical", "description": "获取个股技术面(均线/MACD/量比/止损)。", "parameters": {"type": "object", "properties": {"symbol": {"type": "string"}}, "required": ["symbol"]}}},
    {"type": "function", "function": {"name": "tool_match_historical_impact", "description": "分析某个事件（如回购、减持）在历史库中的相似事件，用到语义匹配。", "parameters": {"type": "object", "properties": {"event_description": {"type": "string"}}, "required": ["event_description"]}}}
]
tool_map = {"tool_analyze_technical": tool_analyze_technical, "tool_match_historical_impact": tool_match_historical_impact}

# ============================================================
# 4. UI 布局 (略缩，完全兼容之前的界面)
# ============================================================
st.set_page_config(page_title="AI 短线投研工作站", layout="wide")
st.markdown("<h2 style='text-align: center;'>📈 散户全能作战指挥中心</h2>", unsafe_allow_html=True)

with st.sidebar:
    mode = st.radio("功能模块", ["单股深度看盘", "自选股批量扫描"])
    if mode == "单股深度看盘":
        chart_symbol = st.text_input("输入个股代码", value="600519")
        view_mode = st.radio("图表视图", ["日K线", "实时分时图"])
    else:
        batch_input = st.text_area("输入多个代码 (逗号或回车分隔)", "600519\n000858\n300750")
    
    st.markdown("---")
    if st.button("🔄 强制刷新最新数据", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
        
    st.markdown("---")
    api_key = st.text_input("DeepSeek API Key", type="password")

col_main, col_right = st.columns([1.5, 1])

# 右侧面板
with col_right:
    st.subheader("🔥 市场情绪")
    sent = get_market_sentiment()
    c1, c2, c3 = st.columns(3)
    c1.metric("上涨", sent["up"]); c2.metric("下跌", sent["down"]); c3.metric("涨停", sent["limit_up"])
    
    st.subheader("🚀 热门概念 Top 10")
    hot_df = get_hot_sectors()
    if not hot_df.empty: st.dataframe(hot_df, use_container_width=True, hide_index=True)
    
    st.subheader("🐉 最新龙虎榜")
    lhb_df = get_lhb_data()
    if not lhb_df.empty: st.dataframe(lhb_df, use_container_width=True, hide_index=True)
    
    st.subheader("💬 AI 分析")
    if "messages" not in st.session_state: st.session_state.messages = []
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]): st.markdown(msg["content"])
        
    if prompt := st.chat_input("问点关于大盘、回购事件的疑问..."):
        if not api_key: st.warning("⚠️ 请先填入 API Key")
        else:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"): st.markdown(prompt)
            client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
            messages = [{"role": "system", "content": "你是一个短线交易员。结合技术面和历史匹配工具回答。"}] + st.session_state.messages
            
            with st.chat_message("assistant"):
                with st.spinner("思考中..."):
                    for step in range(3):
                        response = client.chat.completions.create(model="deepseek-chat", messages=messages, tools=tools_schema)
                        msg_obj = response.choices[0].message
                        messages.append(msg_obj)
                        if not msg_obj.tool_calls:
                            st.markdown(msg_obj.content)
                            st.session_state.messages.append({"role": "assistant", "content": msg_obj.content})
                            break
                        for tc in msg_obj.tool_calls:
                            fn_name = tc.function.name
                            args = json.loads(tc.function.arguments)
                            with st.expander(f"🔧 调用 `{fn_name}`", expanded=True):
                                res = tool_map[fn_name](**args)
                                st.write(f"结果: {res}")
                            messages.append({"role": "tool", "tool_call_id": tc.id, "content": res})

# 左侧面板
with col_main:
    if mode == "单股深度看盘":
        try:
            m = calculate_technical_metrics(chart_symbol)
            if view_mode == "日K线":
                df_k = m["df"].tail(60)
                fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.75, 0.25])
                fig.add_trace(go.Candlestick(x=df_k['date'], open=df_k['open'], high=df_k['high'], low=df_k['low'], close=df_k['close'], increasing_line_color='#FF4B4B', decreasing_line_color='#00CC96', name='K线'), row=1, col=1)
                fig.add_trace(go.Scatter(x=df_k['date'], y=df_k['close'].rolling(5).mean(), name='MA5', line=dict(color='white')), row=1, col=1)
                fig.add_trace(go.Scatter(x=df_k['date'], y=df_k['close'].rolling(20).mean(), name='MA20', line=dict(color='purple')), row=1, col=1)
                fig.add_trace(go.Bar(x=df_k['date'], y=df_k['volume'], marker_color=['#FF4B4B' if c > o else '#00CC96' for c, o in zip(df_k['close'], df_k['open'])]), row=2, col=1)
                fig.update_layout(xaxis_rangeslider_visible=False, height=450, template="plotly_dark")
                fig.update_xaxes(type='category')
                st.plotly_chart(fig, use_container_width=True)
            else:
                st_autorefresh(interval=10000, key="ref")
                df_min = get_intraday_data(chart_symbol)
                if not df_min.empty:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=df_min['datetime'], y=df_min['close'], name='价格', line=dict(color='white')))
                    fig.add_trace(go.Scatter(x=df_min['datetime'], y=df_min['均价'], name='均价', line=dict(color='yellow')))
                    fig.update_layout(height=400, template="plotly_dark")
                    st.plotly_chart(fig, use_container_width=True)
            
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("最新价", m['最新价']); c2.metric("量比", m['量比']); c3.metric("MACD", m['MACD']); c4.metric("止损", m['止损位'])
        except Exception as e:
            st.error(f"加载失败: {e}")
    else:
        st.subheader("🔍 自选股批量扫描")
        if st.button("开始扫描"):
            codes = [c.strip() for c in batch_input.replace("，", ",").replace("\n", ",").split(",") if c.strip()]
            results = []
            for code in codes:
                try:
                    m = calculate_technical_metrics(code)
                    del m['df']
                    results.append(m)
                except: pass
            if results: st.dataframe(pd.DataFrame(results), use_container_width=True)