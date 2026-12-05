import streamlit as st
import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt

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

st.title("한국 · 미국 Fear & Greed Index + EMA20 + Oscillator")

# --- 사이드바 설정 ---
with st.sidebar:
    st.header("차트 설정")
    period_map = {"6 Months": 126, "1 Year": 252, "2 Years": 504}
    period_label = st.selectbox("표시 기간", list(period_map.keys()), index=1)
    display_days = period_map[period_label]
    ema_long = st.slider("기준 이동평균 (EMA)", min_value=10, max_value=40, value=20)
    ema_short = st.slider("단기 오실레이터 스무딩", min_value=3, max_value=12, value=5)
    if st.button("데이터 새로고침"):
        st.cache_data.clear()
        st.rerun()

# --- 데이터 수집 (1시간 캐싱) ---
@st.cache_data(ttl=3600)
def load_kr_data():
    tickers = ['^KS11', '^KQ11', 'KRW=X']
    raw = yf.download(tickers, period='3y', auto_adjust=True, progress=False)['Close']
    ks_dates = raw['^KS11'].dropna().index
    close = raw.ffill().loc[ks_dates].dropna()

    ind = pd.DataFrame(index=close.index)
    ind['momentum'] = close['^KS11'] / close['^KS11'].rolling(120).mean() - 1
    ind['kosdaq_rel'] = close['^KQ11'] / close['^KS11']
    ind['vol_inv'] = -close['^KS11'].pct_change().rolling(20).std()
    ind['fx_inv'] = -close['KRW=X']

    try:
        from pykrx import stock
        trading = stock.get_market_trading_value_by_date(
            close.index[0].strftime('%Y%m%d'), close.index[-1].strftime('%Y%m%d'), 'KOSPI'
        )
        ind['foreign'] = trading['외국인합계'].rolling(20).sum().reindex(ind.index).ffill()
    except Exception:
        pass
    return close['^KS11'], ind

@st.cache_data(ttl=3600)
def load_us_data():
    tickers = ['^GSPC', '^VIX', 'SPY', 'TLT', 'HYG', 'IEF']
    raw = yf.download(tickers, period='3y', auto_adjust=True, progress=False)['Close']
    sp_dates = raw['^GSPC'].dropna().index
    close = raw.ffill().loc[sp_dates].dropna()

    ind = pd.DataFrame(index=close.index)
    ind['momentum'] = close['^GSPC'] / close['^GSPC'].rolling(125).mean() - 1
    ind['vix_inv'] = -close['^VIX']
    ind['safe_hav'] = close['SPY'] / close['TLT']
    ind['junk_bnd'] = close['HYG'] / close['IEF']
    return close['^GSPC'], ind

def calc_df(price, ind, ema_long, ema_short, display_days):
    df = pd.DataFrame(index=price.index)
    df['price'] = price
    df['fg'] = (ind.rolling(252).rank(pct=True) * 100).mean(axis=1).ewm(span=3).mean()
    df['ema'] = df['fg'].ewm(span=ema_long).mean()
    df['osc'] = (df['fg'].ewm(span=ema_short).mean() - df['ema']) / 100.0
    return df.dropna().tail(display_days)

def plot_triple_axis(df, index_name, ema_long, period_label):
    latest_fg = df['fg'].iloc[-1]
    latest_ema = df['ema'].iloc[-1]
    latest_osc = df['osc'].iloc[-1]

    fig, ax1 = plt.subplots(figsize=(14, 6))
    l1 = ax1.plot(df.index, df['fg'], color='#1f77b4', linewidth=2, label='Fear & Greed Index')
    l2 = ax1.plot(df.index, df['ema'], color='#ff7f0e', linewidth=1.8, label=f'F&G EMA{ema_long}')
    ax1.set_ylabel('Fear & Greed Index', color='#1f77b4')
    ax1.tick_params(axis='y', colors='#1f77b4')
    ax1.set_ylim(0, 100)
    ax1.grid(axis='x', linestyle=':', alpha=0.4)
    for y in [20, 50, 80]:
        ax1.axhline(y, color='gray', linestyle='--', linewidth=0.7, alpha=0.6)

    ax2 = ax1.twinx()
    l3 = ax2.plot(df.index, df['price'], color='gray', linewidth=1.2, alpha=0.75, label=index_name)
    ax2.set_ylabel(index_name, color='gray')
    ax2.tick_params(axis='y', colors='gray')

    ax3 = ax1.twinx()
    ax3.spines['right'].set_position(('outward', 60))
    l4 = ax3.plot(df.index, df['osc'], color='#7b68ee', linewidth=1.6, label='Fear & Greed Oscillator')
    ax3.axhline(0, color='#7b68ee', linestyle='-', linewidth=0.8, alpha=0.45)
    ax3.set_ylabel('Oscillator', color='#7b68ee')
    ax3.tick_params(axis='y', colors='#7b68ee')
    max_abs = max(abs(df['osc'].min()), abs(df['osc'].max())) * 1.15
    if max_abs > 0:
        ax3.set_ylim(-max_abs, max_abs)

    lines = l1 + l2 + l4 + l3
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper left', ncol=2, frameon=True, fontsize=9)
    plt.title(
        f"{index_name} - Fear & Greed Index + EMA{ema_long} + Oscillator ({period_label})\n"
        f"Fear & Greed {latest_fg:.1f} | EMA{ema_long} {latest_ema:.1f} | Oscillator {latest_osc:.4f}",
        fontsize=12
    )
    ax1.set_xlabel('Date')
    plt.tight_layout()
    return fig

with st.spinner("최신 시장 데이터를 불러오는 중입니다..."):
    kr_price, kr_ind = load_kr_data()
    us_price, us_ind = load_us_data()

kr_df = calc_df(kr_price, kr_ind, ema_long, ema_short, display_days)
us_df = calc_df(us_price, us_ind, ema_long, ema_short, display_days)

col1, col2 = st.columns(2)
with col1:
    st.metric(
        f"한국 Fear & Greed ({kr_df.index[-1].strftime('%Y-%m-%d')})",
        f"{kr_df['fg'].iloc[-1]:.1f}",
        f"Osc {kr_df['osc'].iloc[-1]:+.4f}"
    )
with col2:
    st.metric(
        f"미국 Fear & Greed ({us_df.index[-1].strftime('%Y-%m-%d')})",
        f"{us_df['fg'].iloc[-1]:.1f}",
        f"Osc {us_df['osc'].iloc[-1]:+.4f}"
    )

tab1, tab2, tab3 = st.tabs(["한국 시장 (KOSPI)", "미국 시장 (S&P 500)", "한·미 오실레이터 비교"])

with tab1:
    fig_kr = plot_triple_axis(kr_df, "KOSPI", ema_long, period_label)
    st.pyplot(fig_kr)
    plt.close(fig_kr)

with tab2:
    fig_us = plot_triple_axis(us_df, "S&P 500", ema_long, period_label)
    st.pyplot(fig_us)
    plt.close(fig_us)

with tab3:
    comp = pd.concat([kr_df['osc'].rename('KOSPI Osc'), us_df['osc'].rename('S&P 500 Osc')], axis=1).ffill().dropna()
    fig_c, ax = plt.subplots(figsize=(14, 5))
    ax.plot(comp.index, comp['KOSPI Osc'], color='#7b68ee', linewidth=1.8, label='KOSPI Oscillator')
    ax.plot(comp.index, comp['S&P 500 Osc'], color='#1f77b4', linewidth=1.8, label='S&P 500 Oscillator')
    ax.axhline(0, color='gray', linestyle='--', linewidth=0.8)
    ax.set_ylabel('Oscillator')
    ax.set_xlabel('Date')
    ax.legend(loc='upper left')
    ax.grid(linestyle=':', alpha=0.4)
    plt.title(f"KOSPI vs S&P 500 Fear & Greed Oscillator ({period_label})")
    plt.tight_layout()
    st.pyplot(fig_c)
    plt.close(fig_c)
