import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="한·미 Fear & Greed 대시보드", layout="wide")

# --- 선택적 비밀번호 잠금 (Secrets에 APP_PASSWORD 등록 시 자동 작동) ---
try:
    app_pwd = st.secrets.get("APP_PASSWORD")
except Exception:
    app_pwd = None

if app_pwd and not st.session_state.get("authenticated"):
    st.title("접근 권한 확인")
    pwd = st.text_input("비밀번호를 입력하세요", type="password")
    if st.button("입장"):
        if pwd == app_pwd:
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("비밀번호가 올바르지 않습니다.")
    st.stop()

st.title("한국 · 미국 Fear & Greed 오실레이터")

# --- 사이드바 설정 ---
with st.sidebar:
    st.header("차트 설정")
    period = st.selectbox("조회 기간", ["2y", "3y", "5y"], index=1)
    ema_span = st.slider("스무딩 기간 (EMA)", min_value=3, max_value=15, value=5)
    upper_th = st.slider("과열 기준선", min_value=65, max_value=90, value=75)
    lower_th = st.slider("과매도 기준선", min_value=10, max_value=35, value=25)
    if st.button("데이터 새로고침"):
        st.cache_data.clear()
        st.rerun()

# --- 데이터 수집 (1시간 캐싱) ---
@st.cache_data(ttl=3600)
def load_us_data(period):
    tickers = ['^GSPC', '^VIX', 'SPY', 'TLT', 'HYG', 'IEF']
    raw = yf.download(tickers, period=period, auto_adjust=True, progress=False)['Close']
    sp_dates = raw['^GSPC'].dropna().index
    close = raw.ffill().loc[sp_dates].dropna()

    ind = pd.DataFrame(index=close.index)
    ind['모멘텀(S&P500)'] = close['^GSPC'] / close['^GSPC'].rolling(125).mean() - 1
    ind['변동성(VIX 역방향)'] = -close['^VIX']
    ind['안전자산(SPY/TLT)'] = close['SPY'] / close['TLT']
    ind['위험선호(HYG/IEF)'] = close['HYG'] / close['IEF']
    return close['^GSPC'], ind

@st.cache_data(ttl=3600)
def load_kr_data(period):
    tickers = ['^KS11', '^KQ11', 'KRW=X']
    raw = yf.download(tickers, period=period, auto_adjust=True, progress=False)['Close']
    ks_dates = raw['^KS11'].dropna().index
    close = raw.ffill().loc[ks_dates].dropna()

    ind = pd.DataFrame(index=close.index)
    ind['모멘텀(KOSPI)'] = close['^KS11'] / close['^KS11'].rolling(120).mean() - 1
    ind['코스닥 상대강도'] = close['^KQ11'] / close['^KS11']
    ind['변동성(역방향)'] = -close['^KS11'].pct_change().rolling(20).std()
    ind['원/달러(역방향)'] = -close['KRW=X']

    try:
        from pykrx import stock
        start_str = close.index[0].strftime('%Y%m%d')
        end_str = close.index[-1].strftime('%Y%m%d')
        trading = stock.get_market_trading_value_by_date(start_str, end_str, 'KOSPI')
        ind['외국인 20일 수급'] = trading['외국인합계'].rolling(20).sum().reindex(ind.index).ffill()
    except Exception:
        pass
    return close['^KS11'], ind

def calc_oscillator(ind, span):
    scores = ind.rolling(252).rank(pct=True) * 100
    osc = scores.mean(axis=1).ewm(span=span).mean().dropna()
    return osc, scores.loc[osc.index]

def get_status(val, upper, lower):
    if val >= upper:
        return "과열 (탐욕)"
    elif val <= lower:
        return "과매도 (공포)"
    return "중립"

def build_chart(price, osc, price_name, osc_name, upper, lower):
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        row_heights=[0.55, 0.45], subplot_titles=(price_name, osc_name)
    )
    fig.add_trace(go.Scatter(x=price.index, y=price, name=price_name, line=dict(color='#1f77b4')), row=1, col=1)
    fig.add_trace(go.Scatter(x=osc.index, y=osc, name=osc_name, line=dict(color='#ff7f0e', width=2)), row=2, col=1)
    fig.add_hrect(y0=upper, y1=100, fillcolor='red', opacity=0.12, line_width=0, row=2, col=1)
    fig.add_hrect(y0=0, y1=lower, fillcolor='green', opacity=0.12, line_width=0, row=2, col=1)
    fig.add_hline(y=50, line_dash='dot', line_color='gray', row=2, col=1)
    fig.update_layout(height=620, template='plotly_white', hovermode='x unified', showlegend=False)
    fig.update_yaxes(range=[0, 100], row=2, col=1)
    return fig

with st.spinner("최신 시장 데이터를 불러오는 중입니다..."):
    us_price, us_ind = load_us_data(period)
    kr_price, kr_ind = load_kr_data(period)

us_osc, us_scores = calc_oscillator(us_ind, ema_span)
kr_osc, kr_scores = calc_oscillator(kr_ind, ema_span)

col1, col2 = st.columns(2)
with col1:
    us_now, us_prev = us_osc.iloc[-1], us_osc.iloc[-2]
    st.metric(
        label=f"미국 Fear & Greed ({us_osc.index[-1].strftime('%Y-%m-%d')}) · {get_status(us_now, upper_th, lower_th)}",
        value=f"{us_now:.1f}", delta=f"{us_now - us_prev:+.1f}"
    )
with col2:
    kr_now, kr_prev = kr_osc.iloc[-1], kr_osc.iloc[-2]
    st.metric(
        label=f"한국 Fear & Greed ({kr_osc.index[-1].strftime('%Y-%m-%d')}) · {get_status(kr_now, upper_th, lower_th)}",
        value=f"{kr_now:.1f}", delta=f"{kr_now - kr_prev:+.1f}"
    )

tab1, tab2, tab3 = st.tabs(["미국 시장", "한국 시장", "한·미 동시 비교"])

with tab1:
    st.plotly_chart(build_chart(us_price.loc[us_osc.index], us_osc, "S&P 500", "미국 오실레이터", upper_th, lower_th), use_container_width=True)
    with st.expander("미국 세부 지표 최근 점수 보기"):
        st.dataframe(us_scores.tail(10).round(1).sort_index(ascending=False), use_container_width=True)

with tab2:
    st.plotly_chart(build_chart(kr_price.loc[kr_osc.index], kr_osc, "KOSPI", "한국 오실레이터", upper_th, lower_th), use_container_width=True)
    with st.expander("한국 세부 지표 최근 점수 보기"):
        st.dataframe(kr_scores.tail(10).round(1).sort_index(ascending=False), use_container_width=True)

with tab3:
    comp = pd.concat([us_osc.rename("미국"), kr_osc.rename("한국")], axis=1).ffill().dropna()
    fig_comp = go.Figure()
    fig_comp.add_trace(go.Scatter(x=comp.index, y=comp["미국"], name="미국", line=dict(color='#1f77b4', width=2)))
    fig_comp.add_trace(go.Scatter(x=comp.index, y=comp["한국"], name="한국", line=dict(color='#ff7f0e', width=2)))
    fig_comp.add_hrect(y0=upper_th, y1=100, fillcolor='red', opacity=0.10, line_width=0)
    fig_comp.add_hrect(y0=0, y1=lower_th, fillcolor='green', opacity=0.10, line_width=0)
    fig_comp.update_layout(height=500, template='plotly_white', hovermode='x unified', yaxis=dict(range=[0, 100]))
    st.plotly_chart(fig_comp, use_container_width=True)
