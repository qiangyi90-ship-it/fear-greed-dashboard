import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go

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
    fg_smooth = st.slider("노이즈 완화 (EMA, 권장 2~3)", min_value=1, max_value=7, value=2)
    if st.button("데이터 새로고침"):
        st.cache_data.clear()
        st.rerun()

# --- 데이터 수집 (최근 5년, 1시간 캐싱) ---
@st.cache_data(ttl=3600)
def load_kr_data():
    # 한국 시장: 단·중기 순환 속도에 맞춰 20일/60일 모멘텀, 120일 고저, 15일 변동성, 30일 환율, 10일 외국인 수급 적용
    tickers = ['^KS11', 'KRW=X']
    raw = yf.download(tickers, period='5y', auto_adjust=True, progress=False)['Close']
    ks_dates = raw['^KS11'].dropna().index
    close = raw.ffill().loc[ks_dates].dropna()

    ks = close['^KS11']
    low120 = ks.rolling(120).min()
    high120 = ks.rolling(120).max()
    vol15 = ks.pct_change().rolling(15).std()

    ind = pd.DataFrame(index=close.index)
    ind['mom20'] = ks / ks.rolling(20).mean() - 1
    ind['mom60'] = ks / ks.rolling(60).mean() - 1
    ind['pos120'] = (ks - low120) / (high120 - low120).replace(0, np.nan)
    ind['vol_ratio_inv'] = -(vol15 / vol15.rolling(60).mean() - 1)
    ind['fx_trend_inv'] = -(close['KRW=X'] / close['KRW=X'].rolling(30).mean() - 1)

    try:
        from pykrx import stock
        trading = stock.get_market_trading_value_by_date(
            close.index[0].strftime('%Y%m%d'), close.index[-1].strftime('%Y%m%d'), 'KOSPI'
        )
        ind['foreign10'] = trading['외국인합계'].rolling(10).sum().reindex(ind.index).ffill()
    except Exception:
        pass
    return ks, ind

@st.cache_data(ttl=3600)
def load_us_data():
    # 미국 시장: CNN Fear & Greed 핵심 구조 유지
    tickers = ['^GSPC', '^VIX', 'SPY', 'RSP', 'TLT', 'HYG', 'LQD']
    raw = yf.download(tickers, period='5y', auto_adjust=True, progress=False)['Close']
    sp_dates = raw['^GSPC'].dropna().index
    close = raw.ffill().loc[sp_dates].dropna()

    sp = close['^GSPC']
    low252 = sp.rolling(252).min()
    high252 = sp.rolling(252).max()

    ind = pd.DataFrame(index=close.index)
    ind['mom125'] = sp / sp.rolling(125).mean() - 1
    ind['pos52w'] = (sp - low252) / (high252 - low252).replace(0, np.nan)
    ind['breadth'] = (close['RSP'] / close['SPY']).pct_change(20)
    ind['vix_ma50_inv'] = -(close['^VIX'] / close['^VIX'].rolling(50).mean() - 1)
    ind['safe_haven'] = close['SPY'].pct_change(20) - close['TLT'].pct_change(20)
    ind['junk_demand'] = close['HYG'] / close['LQD']
    return sp, ind

def zscore_to_100(ind, window=252, scale=0.85):
    mean = ind.rolling(window).mean()
    std = ind.rolling(window).std().replace(0, np.nan)
    z = (ind - mean) / std
    return 100.0 / (1.0 + np.exp(-z * scale))

def calc_full_df(price, ind, ema_long, fg_smooth, window=252, scale=0.85):
    df = pd.DataFrame(index=price.index)
    df['price'] = price
    scores = zscore_to_100(ind, window=window, scale=scale)
    raw_fg = scores.mean(axis=1)
    df['fg'] = raw_fg if fg_smooth == 1 else raw_fg.ewm(span=fg_smooth).mean()
    df['ema'] = df['fg'].ewm(span=ema_long).mean()
    df['osc'] = (df['fg'] - df['ema']) / 500.0
    return df.dropna()

def analyze_zones(full_df):
    tmp = full_df[['price', 'fg']].copy()
    tmp['r5'] = (tmp['price'].shift(-5) / tmp['price'] - 1) * 100
    tmp['r20'] = (tmp['price'].shift(-20) / tmp['price'] - 1) * 100
    tmp['r60'] = (tmp['price'].shift(-60) / tmp['price'] - 1) * 100
    bins = [0, 20, 40, 60, 80, 100]
    labels = ['0~20 (극단적 공포)', '20~40 (공포)', '40~60 (중립)', '60~80 (탐욕)', '80~100 (극단적 탐욕)']
    tmp['구간'] = pd.cut(tmp['fg'], bins=bins, labels=labels, include_lowest=True)

    rows = []
    for label in labels:
        sub = tmp[tmp['구간'] == label]
        s5, s20, s60 = sub['r5'].dropna(), sub['r20'].dropna(), sub['r60'].dropna()
        rows.append({
            'Fear & Greed 구간': label,
            '표본(일)': len(sub),
            '1주 평균(%)': round(s5.mean(), 2) if len(s5) else None,
            '1주 상승확률(%)': round((s5 > 0).mean() * 100, 1) if len(s5) else None,
            '1개월 평균(%)': round(s20.mean(), 2) if len(s20) else None,
            '1개월 상승확률(%)': round((s20 > 0).mean() * 100, 1) if len(s20) else None,
            '3개월 평균(%)': round(s60.mean(), 2) if len(s60) else None,
            '3개월 상승확률(%)': round((s60 > 0).mean() * 100, 1) if len(s60) else None,
        })
    return pd.DataFrame(rows)

def plot_triple_axis_plotly(df, index_name, ema_long, period_label):
    latest_fg = df['fg'].iloc[-1]
    latest_ema = df['ema'].iloc[-1]
    latest_osc = df['osc'].iloc[-1]

    max_abs = max(abs(df['osc'].min()), abs(df['osc'].max())) * 1.15
    if max_abs == 0:
        max_abs = 0.02

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df.index, y=df['fg'], name='Fear & Greed Index',
        line=dict(color='#1f77b4', width=2.2), yaxis='y',
        hovertemplate='%{y:.1f}'
    ))
    fig.add_trace(go.Scatter(
        x=df.index, y=df['ema'], name=f'F&G EMA{ema_long}',
        line=dict(color='#ff7f0e', width=1.8), yaxis='y',
        hovertemplate='%{y:.1f}'
    ))
    fig.add_trace(go.Scatter(
        x=df.index, y=df['price'], name=index_name,
        line=dict(color='gray', width=1.3), opacity=0.8, yaxis='y2',
        hovertemplate='%{y:,.1f}'
    ))
    fig.add_trace(go.Scatter(
        x=df.index, y=df['osc'], name='Fear & Greed Oscillator',
        line=dict(color='#7b68ee', width=1.7), yaxis='y3',
        hovertemplate='%{y:+.4f}'
    ))

    shapes = []
    for y_val in [20, 50, 80]:
        shapes.append(dict(
            type='line', xref='paper', x0=0, x1=0.86, yref='y', y0=y_val, y1=y_val,
            line=dict(color='gray', width=0.8, dash='dot')
        ))
    shapes.append(dict(
        type='line', xref='paper', x0=0, x1=0.86, yref='y3', y0=0, y1=0,
        line=dict(color='#7b68ee', width=0.9, dash='solid')
    ))

    fig.update_layout(
        title=dict(
            text=(
                f"{index_name} - Fear & Greed Index + EMA{ema_long} + Oscillator ({period_label})<br>"
                f"<sup>Fear & Greed {latest_fg:.1f} | EMA{ema_long} {latest_ema:.1f} | Oscillator {latest_osc:+.4f}</sup>"
            ),
            x=0.5, xanchor='center'
        ),
        height=620,
        template='plotly_white',
        hovermode='x unified',
        shapes=shapes,
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='left', x=0),
        margin=dict(l=60, r=70, t=90, b=50),
        xaxis=dict(
            domain=[0.0, 0.86],
            showspikes=True, spikemode='across', spikesnap='cursor',
            spikecolor='gray', spikethickness=1, spikedash='dot'
        ),
        yaxis=dict(
            title=dict(text='Fear & Greed Index', font=dict(color='#1f77b4')),
            tickfont=dict(color='#1f77b4'),
            range=[0, 100],
            showspikes=True, spikemode='across',
            spikecolor='gray', spikethickness=1, spikedash='dot'
        ),
        yaxis2=dict(
            title=dict(text=index_name, font=dict(color='gray')),
            tickfont=dict(color='gray'),
            anchor='x', overlaying='y', side='right'
        ),
        yaxis3=dict(
            title=dict(text='Oscillator', font=dict(color='#7b68ee')),
            tickfont=dict(color='#7b68ee'),
            anchor='free', overlaying='y', side='right', position=0.96,
            range=[-max_abs, max_abs]
        )
    )
    return fig

with st.spinner("최근 5년 시장 데이터를 불러오는 중입니다..."):
    kr_price, kr_ind = load_kr_data()
    us_price, us_ind = load_us_data()

# 한국은 120일 기준(scale=1.0)으로 더 민감하게, 미국은 252일 기준(scale=0.85) 유지
kr_full = calc_full_df(kr_price, kr_ind, ema_long, fg_smooth, window=120, scale=1.0)
us_full = calc_full_df(us_price, us_ind, ema_long, fg_smooth, window=252, scale=0.85)

kr_df = kr_full.tail(display_days)
us_df = us_full.tail(display_days)

col1, col2 = st.columns(2)
with col1:
    kr_diff = kr_df['fg'].iloc[-1] - kr_df['fg'].iloc[-2]
    st.metric(
        f"한국 Fear & Greed ({kr_df.index[-1].strftime('%Y-%m-%d')}) · Osc {kr_df['osc'].iloc[-1]:+.4f}",
        f"{kr_df['fg'].iloc[-1]:.1f}",
        f"{kr_diff:+.1f} (전일 대비)"
    )
with col2:
    us_diff = us_df['fg'].iloc[-1] - us_df['fg'].iloc[-2]
    st.metric(
        f"미국 Fear & Greed ({us_df.index[-1].strftime('%Y-%m-%d')}) · Osc {us_df['osc'].iloc[-1]:+.4f}",
        f"{us_df['fg'].iloc[-1]:.1f}",
        f"{us_diff:+.1f} (전일 대비)"
    )

tab1, tab2, tab3 = st.tabs(["한국 시장 (KOSPI)", "미국 시장 (S&P 500)", "한·미 오실레이터 비교"])

with tab1:
    st.plotly_chart(
        plot_triple_axis_plotly(kr_df, "KOSPI", ema_long, period_label),
        use_container_width=True
    )
    st.subheader("KOSPI 구간별 향후 수익률 및 상승 확률 (최근 약 4.5년 데이터)")
    st.dataframe(analyze_zones(kr_full), use_container_width=True, hide_index=True)

with tab2:
    st.plotly_chart(
        plot_triple_axis_plotly(us_df, "S&P 500", ema_long, period_label),
        use_container_width=True
    )
    st.subheader("S&P 500 구간별 향후 수익률 및 상승 확률 (최근 약 4년 데이터)")
    st.dataframe(analyze_zones(us_full), use_container_width=True, hide_index=True)

with tab3:
    comp = pd.concat([kr_df['osc'].rename('KOSPI Osc'), us_df['osc'].rename('S&P 500 Osc')], axis=1).ffill().dropna()
    fig_c = go.Figure()
    fig_c.add_trace(go.Scatter(x=comp.index, y=comp['KOSPI Osc'], name='KOSPI Oscillator', line=dict(color='#7b68ee', width=2), hovertemplate='%{y:+.4f}'))
    fig_c.add_trace(go.Scatter(x=comp.index, y=comp['S&P 500 Osc'], name='S&P 500 Oscillator', line=dict(color='#1f77b4', width=2), hovertemplate='%{y:+.4f}'))
    fig_c.add_hline(y=0, line_dash='dash', line_color='gray')
    fig_c.update_layout(
        title=f"KOSPI vs S&P 500 Fear & Greed Oscillator ({period_label})",
        height=520, template='plotly_white', hovermode='x unified',
        xaxis=dict(showspikes=True, spikemode='across', spikecolor='gray', spikethickness=1, spikedash='dot'),
        yaxis=dict(title='Oscillator', showspikes=True, spikemode='across', spikecolor='gray', spikethickness=1, spikedash='dot')
    )
    st.plotly_chart(fig_c, use_container_width=True)
