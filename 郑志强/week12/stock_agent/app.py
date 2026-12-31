import json
import os
import datetime
import re
import pandas as pd
import streamlit as st
from openai import OpenAI
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config import BASE_DIR, INDEX_DICT, SKILL_INDEX, GLOBAL_CSS
from common.metrics import calculate_advanced_metrics
from tools.stock_tools import tool_find_hot_limit_up, get_watchlist_lhb
from agent.registry import tools_schema, tool_map
from agent.subagent import set_current_api_key, get_sub_total_tokens

os.environ["http_proxy"] = ""
os.environ["https_proxy"] = ""

st.markdown(GLOBAL_CSS, unsafe_allow_html=True)

st.set_page_config(page_title="AI 股票投研工作站", layout="wide")
st.markdown("<h2 style='text-align: center;'>📈 散户全能作战指挥中心</h2>", unsafe_allow_html=True)

if "total_tokens" not in st.session_state:
    st.session_state.total_tokens = 0
if "sub_tokens_reported" not in st.session_state:
    st.session_state.sub_tokens_reported = 0

with st.sidebar:
    st.header("🎯 看盘设置")
    mode = st.radio("分析对象", ["个股", "大盘指数"])
    if mode == "大盘指数":
        selected_name = st.selectbox("选择指数", list(INDEX_DICT.keys()))
        chart_symbol = INDEX_DICT[selected_name]
        is_index = True
    else:
        chart_symbol = st.text_input("输入个股代码 (如 002384)", value="002384")
        is_index = False

    st.markdown("---")
    st.header("🐉 自选监控")
    my_focus_str = ""
    focus_path = os.path.join(BASE_DIR, "my_focus.txt")
    if os.path.exists(focus_path):
        try:
            with open(focus_path, "r", encoding="utf-8") as f:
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
    notes_path = os.path.join(BASE_DIR, "my_notes.txt")
    if os.path.exists(notes_path):
        with open(notes_path, "r", encoding="utf-8") as f:
            st.info(f.read())
    else:
        st.warning("未找到 my_notes.txt（已内置 skills/private_discipline.md 模板）")

    st.markdown("---")
    st.caption(f"💸 本次会话主+子代理消耗: {st.session_state.total_tokens} Tokens")
    st.caption(f"预估费用: 约 {st.session_state.total_tokens * 0.0000015:.4f} 元")

col_main, col_right = st.columns([1.5, 1])

# ----------------- 右侧：持仓输入 + 数据面板 + AI -----------------
with col_right:
    st.markdown("---")
    st.markdown("**📌 持仓加仓 / 做T审查**")
    pos_symbol_input = st.text_input("持仓股票代码", value=chart_symbol, key="pos_symbol_input")

    pc1, pc2, pc3 = st.columns(3)
    with pc1:
        cost_price_input = st.number_input("成本价", min_value=0.0, value=0.0, step=0.01)
    with pc2:
        position_pct_input = st.number_input("当前仓位(占总资金%)", min_value=0.0, max_value=100.0, value=20.0, step=1.0)
    with pc3:
        available_pct_input = st.number_input("可用底仓(占该票持仓%)", min_value=0.0, max_value=100.0, value=50.0, step=5.0)

    if st.button("📌 持仓加仓/做T审查", use_container_width=True):
        if cost_price_input <= 0:
            st.warning("请先填写成本价")
        else:
            st.session_state.quick_prompt = (
                "请先调用 read_skill 读取 position_add_and_t 技能，"
                f"然后调用 tool_position_advisor，参数："
                f"symbol={pos_symbol_input.strip().zfill(6)}, "
                f"cost_price={cost_price_input}, "
                f"position_pct={position_pct_input}, "
                f"available_pct={available_pct_input}。"
                "请告诉我是否满足加仓条件、能不能做T、止损位和仓位上限。"
            )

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

    head_c1, head_c2 = st.columns([1, 1])
    with head_c1:
        if st.button("🧹 清空本轮对话", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    with head_c2:
        st.caption(f"当前消息数: {len(st.session_state.get('messages', []))}")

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
            "然后调用 tool_auction_stocks 筛选竞价最强5票，严格按技能要求输出："
            "竞价价、核心介入区、回踩承接区、突破确认区、竞价锚定止损、短线目标。"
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
        except Exception:
            st.session_state.quick_prompt = (
                "请先调用 read_skill 读取 private_discipline 技能，然后结合我的私人纪律评估当前风险。"
            )

    c5, c6 = st.columns(2)
    if c5.button("📊 大盘复盘与明日情景", use_container_width=True):
        st.session_state.quick_prompt = (
            "请先调用 read_skill 读取 market_review_next_day 技能，"
            "然后调用 tool_market_review 做今日大盘复盘，并给出次日高开/低开/先抑后扬/放量缩量情景预案。"
        )
    if c6.button("🌇 尾盘候选扫描", use_container_width=True):
        st.session_state.quick_prompt = (
            "请先调用 read_skill 读取 tail_market_selection 技能，"
            "然后调用 tool_tail_market_scan 扫描尾盘候选，并注明仅观察、不追高。"
        )

    c7, c8 = st.columns(2)
    if c7.button("🔥 连板梯队与晋级率", use_container_width=True):
        st.session_state.quick_prompt = (
            "请先调用 read_skill 读取 ladder_rotation_weak_to_strong 技能，"
            "然后调用 tool_ladder_and_weak_to_strong 分析连板梯队、板块轮动、高标晋级率和二板弱转强（仅观察）。"
        )
    if c8.button("📝 今日新手复盘", use_container_width=True):
        st.session_state.quick_prompt = (
            "请先调用 read_skill 读取 beginner_review_checklist 技能，"
            "按模板帮我生成今日复盘清单，重点写错误和明日预案。"
        )

    # 复杂多任务：触发子代理派发
    if st.button("🧠 多代理综合复盘 (Subagent)", use_container_width=True, type="secondary"):
        st.session_state.quick_prompt = (
            "这是复杂多任务，请使用 tool_dispatch_subagent 派发子代理并综合：\n"
            "1) name='market_review', task='做今日大盘复盘，给出次日高开/低开/先抑后扬/放量缩量情景预案'\n"
            "2) name='ladder_emotion', task='分析今日连板梯队、板块轮动、高标晋级率，弱转强只观察'\n"
            "3) name='tail_scan', task='扫描尾盘候选，标注仅观察、不追高'\n"
            "等子代理返回后，由你汇总成一份不超400字的综合复盘，必须注明风险和纪律。"
        )
  
    if "messages" not in st.session_state:
        st.session_state.messages = []

    chat_box = st.container(height=560, border=True)

    with chat_box:
        msgs = st.session_state.messages
        recent_n = 6

        if len(msgs) > recent_n:
            with st.expander(f"📜 查看更早历史对话（共 {len(msgs) - recent_n} 条）", expanded=False):
                for msg in msgs[:-recent_n]:
                    with st.chat_message(msg["role"]):
                        content = msg["content"]
                        st.markdown(content[:1500] + ("..." if len(content) > 1500 else ""))

        for msg in msgs[-recent_n:]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    prompt = st.chat_input("输入你想问的问题...")
    if "quick_prompt" in st.session_state and st.session_state.quick_prompt:
        prompt = st.session_state.quick_prompt
        st.session_state.quick_prompt = None

    # 默认使用左侧当前看盘对象
    active_symbol = chart_symbol
    active_is_index = is_index

    # 如果用户提问中明确写了6位股票代码，以用户写的为准
    if prompt:
        m_code = re.search(r"(?<!\d)(\d{6})(?!\d)", str(prompt))
        if m_code:
            code_in_prompt = m_code.group(1)
            idx_values = set(INDEX_DICT.values())
            if code_in_prompt in idx_values and (
                "指数" in prompt or "大盘" in prompt or code_in_prompt not in ("000001",)
            ):
                active_symbol = code_in_prompt
                active_is_index = True
            else:
                active_symbol = code_in_prompt
                active_is_index = False

    # 关键：这里必须与上面的 if prompt 平级/正确缩进
    if prompt:
        if not api_key:
            st.warning("⚠️ 请先填入 API Key")
        else:
            # 主/子代理共用同一个 API Key，但模型不直接传 key
            set_current_api_key(api_key)

            st.session_state.messages.append({"role": "user", "content": prompt})
            client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

            sys_prompt = f"""你是一个顶级A股短线游资交易员，也是我的私人交易教练。
必须严格基于工具返回的数据分析，回答要极度简练、犀利。严禁编造数据；拿不到数据就如实说拿不到。

【核心红线】
1. 竞价/日内推荐必须基于竞价锚定区间，严禁用昨日MA5、布林下轨冒充买入区间。
2. 涉及个股判断必须调用工具，不得仅凭记忆回答。
3. 若盘面违反我的私人纪律，必须严厉警告。

【本轮用户明确指定的股票代码（若提问里没写，则用左侧看盘对象）】
symbol={active_symbol}, is_index={active_is_index}

【左侧当前看盘对象（仅兜底，不要强行覆盖用户明确写的代码）】
symbol={chart_symbol}, is_index={is_index}

【Subagent 派发规则】
- 单票轻量问题（止损、做T、排雷、吸筹/出货、是否建仓）：直接 read_skill + 调对应工具，不要派发子代理。
- 复杂多任务（例如同时做：大盘复盘 + 连板情绪 + 尾盘扫描；或多只票/多维度综合复盘）：必须调用 tool_dispatch_subagent 逐个派发，再由你汇总。
- 可用子代理 name：
  market_review（大盘复盘）、tail_scan（尾盘扫描）、ladder_emotion（连板/晋级率）、
  position_t（持仓做T）、risk_scan（公告排雷）、tech_scan（单票技术面）。
- 派发时把必要参数写进 task，例如股票代码、成本价、当前仓位%、可用底仓%。

{SKILL_INDEX}

遇到具体战法/排雷/纪律审查时，先调用 read_skill 读取对应手册，再严格按手册步骤和输出格式执行。
"""
            messages = [{"role": "system", "content": sys_prompt}] + st.session_state.messages

            with chat_box:
                with st.chat_message("user"):
                    st.markdown(prompt)

                with st.chat_message("assistant"):
                    with st.spinner("游资大脑思考中..."):
                        for step in range(8):
                            response = client.chat.completions.create(
                                model="deepseek-chat",
                                messages=messages,
                                tools=tools_schema
                            )
                            msg_obj = response.choices[0].message
                            messages.append(msg_obj)

                            if hasattr(response, "usage") and response.usage:
                                st.session_state.total_tokens += (
                                    response.usage.prompt_tokens + response.usage.completion_tokens
                                )

                            if not msg_obj.tool_calls:
                                st.markdown(msg_obj.content)
                                st.session_state.messages.append(
                                    {"role": "assistant", "content": msg_obj.content}
                                )
                                break

                            for tc in msg_obj.tool_calls:
                                fn_name = tc.function.name
                                args = json.loads(tc.function.arguments)
                                print(f"[TOOL] {fn_name} args={args}")
                                if fn_name == "tool_analyze_technical":
                                    if not args.get("symbol"):
                                        args["symbol"] = active_symbol
                                        args["is_index"] = active_is_index
                                    else:
                                        args["symbol"] = str(args["symbol"]).strip().zfill(6)
                                        if "is_index" not in args:
                                            args["is_index"] = (
                                                args["symbol"] in INDEX_DICT.values() and active_is_index
                                            )

                                with st.expander(f"🔧 调用 `{fn_name}`（点击展开结果）", expanded=False):
                                    try:
                                        res = tool_map[fn_name](**args)
                                    except Exception as e:
                                        res = f"工具执行失败: {e}"
                                    st.write(str(res)[:3000] + ("..." if len(str(res)) > 3000 else ""))

                                messages.append(
                                    {"role": "tool", "tool_call_id": tc.id, "content": str(res)}
                                )

            # 合并子代理 token 到会话统计
            current_sub = get_sub_total_tokens()
            delta_sub = current_sub - st.session_state.get("sub_tokens_reported", 0)
            if delta_sub > 0:
                st.session_state.total_tokens += delta_sub
                st.session_state.sub_tokens_reported = current_sub

# ----------------- 左侧：专业图表 + 新手辅助区 -----------------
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

        st.markdown("---")
        st.markdown("### 🧮 新手交易辅助区")
        tab1, tab2, tab3 = st.tabs(["自选股速览", "仓位/止损计算器", "今日计划便签"])

        with tab1:
            if st.button("📋 加载自选股速览（最多8只）", use_container_width=True):
                if my_focus_str:
                    codes = [c.strip() for c in my_focus_str.split(",") if c.strip()][:8]
                    rows = []
                    for code in codes:
                        try:
                            mm = calculate_advanced_metrics(code, is_index=False)
                            rows.append({
                                "代码": code,
                                "现价": round(float(mm["最新价"]), 2),
                                "MA5状态": mm["MA5状态"],
                                "MACD": mm["MACD"],
                                "量比": mm["量比"],
                                "止损": mm["止损位"],
                                "止盈": mm["止盈位"],
                            })
                        except Exception:
                            rows.append({"代码": code, "现价": "读取失败", "MA5状态": "-", "MACD": "-", "量比": "-", "止损": "-", "止盈": "-"})
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                    st.caption("最多展示前8只，避免批量请求触发限流。")
                else:
                    st.info("未加载 my_focus.txt")
            else:
                st.caption("为避免页面自动批量请求触发限流，点击按钮后再加载。")

        with tab2:
            cc1, cc2, cc3, cc4 = st.columns(4)
            with cc1:
                total_cap = st.number_input("总资金(元)", min_value=0.0, value=100000.0, step=1000.0)
            with cc2:
                risk_pct = st.number_input("单笔最大亏损%", min_value=0.1, max_value=10.0, value=1.0, step=0.1)
            with cc3:
                entry_price = st.number_input("计划买入价", min_value=0.0, value=10.0, step=0.01)
            with cc4:
                stop_price = st.number_input("止损价", min_value=0.0, value=9.5, step=0.01)

            target_price = st.number_input("目标止盈价(可选)", min_value=0.0, value=11.0, step=0.01)

            if entry_price > 0 and stop_price > 0 and entry_price > stop_price and total_cap > 0:
                risk_amount = total_cap * risk_pct / 100.0
                per_share_risk = entry_price - stop_price
                max_shares = int(risk_amount / per_share_risk // 100 * 100)
                position_amount = max_shares * entry_price
                position_pct = position_amount / total_cap * 100
                reward_ratio = (target_price - entry_price) / per_share_risk if target_price > entry_price else 0

                st.success(
                    f"按单笔风险 {risk_pct:.1f}% 计算：最多可买约 **{max_shares} 股**，"
                    f"占用资金约 **{position_amount:,.0f} 元**（仓位 {position_pct:.1f}%），"
                    f"最大亏损约 **{risk_amount:,.0f} 元**；"
                    f"若止盈 {target_price:.2f}，盈亏比约 **{reward_ratio:.2f} : 1**。"
                )
                if position_pct > 30:
                    st.warning("⚠️ 单票仓位超过30%，新手建议控制仓位。")
            else:
                st.info("请输入有效价格：计划买入价必须大于止损价。")

        with tab3:
            plan_file = os.path.join(BASE_DIR, "daily_plan.txt")
            default_text = ""
            if os.path.exists(plan_file):
                try:
                    with open(plan_file, "r", encoding="utf-8") as f:
                        default_text = f.read()
                except Exception:
                    pass
            plan_text = st.text_area(
                "今日交易计划 / 盘后复盘（本地保存，不耗Token）",
                value=default_text,
                height=180
            )
            if st.button("💾 保存今日计划"):
                try:
                    with open(plan_file, "w", encoding="utf-8") as f:
                        f.write(plan_text)
                    st.success("已保存到 daily_plan.txt")
                except Exception as e:
                    st.error(f"保存失败: {e}")
    except Exception as e:
        st.error(f"⚠️ {e}")