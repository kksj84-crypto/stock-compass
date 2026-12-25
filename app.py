import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime

# ---------------------------------------------------------
# 1. 페이지 설정 및 반응형 다크모드 CSS (모바일 2x2 적용)
# ---------------------------------------------------------
st.set_page_config(
    page_title="투자 나침반 · 찐공포 & 거시 방어",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
    .stApp { background-color: #0b101b; color: #e6edf7; }
    .block-container { padding-top: 3.8rem; padding-bottom: 3rem; max-width: 1180px; }
    .card {
        background-color: #131b2b;
        border: 1px solid #222f46;
        border-radius: 14px;
        padding: 18px 20px;
        margin-bottom: 14px;
    }
    .sub-card {
        background-color: #182235;
        border: 1px solid #263550;
        border-radius: 10px;
        padding: 12px 14px;
    }
    .grid-4 {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 10px;
        margin-top: 14px;
    }
    @media (max-width: 768px) {
        .grid-4 {
            grid-template-columns: repeat(2, 1fr);
            gap: 8px;
        }
    }
    .badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
        margin-right: 6px;
        margin-bottom: 4px;
    }
    .b-red { background: rgba(239,68,68,0.18); color: #f87171; border: 1px solid rgba(239,68,68,0.45); }
    .b-green { background: rgba(16,185,129,0.18); color: #34d399; border: 1px solid rgba(16,185,129,0.45); }
    .b-blue { background: rgba(59,130,246,0.18); color: #60a5fa; border: 1px solid rgba(59,130,246,0.45); }
    .b-gold { background: rgba(245,158,11,0.18); color: #fbbf24; border: 1px solid rgba(245,158,11,0.45); }
    .b-gray { background: rgba(148,163,184,0.14); color: #94a3b8; border: 1px solid rgba(148,163,184,0.3); }
    .title-lg { font-size: 26px; font-weight: 800; margin: 0; }
    .price-xl { font-size: 36px; font-weight: 800; letter-spacing: -0.5px; }
    .muted { color: #94a3b8; font-size: 13px; }
    .section-tag { color: #94a3b8; font-size: 12px; font-weight: 600; margin: 6px 0 4px 2px; }
    .warn-box {
        background: rgba(245,158,11,0.08);
        border-left: 4px solid #f59e0b;
        border-radius: 8px;
        padding: 12px 14px;
        margin-top: 12px;
        font-size: 13.5px;
        line-height: 1.55;
    }
    .stButton > button {
        border-radius: 10px;
        border: 1px solid #2b3b57;
        background-color: #162033;
        color: #e2e8f0;
        font-size: 13px;
        padding: 0.35rem 0.5rem;
    }
    .stButton > button:hover {
        border-color: #f59e0b;
        color: #fbbf24;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 2. 데이터 수집 함수 (5분 캐시 + 수동 새로고침 지원)
# ---------------------------------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def fetch_stock_data(ticker: str):
    t = yf.Ticker(ticker)
    df = t.history(period="3y", interval="1d", auto_adjust=False)
    if df is None or df.empty:
        return None, {}
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    try:
        info = t.info or {}
    except Exception:
        info = {}
    return df, info


@st.cache_data(ttl=300, show_spinner=False)
def fetch_macro_data():
    symbols = {
        "KOSPI": "^KS11",
        "KOSDAQ": "^KQ11",
        "NASDAQ": "^IXIC",
        "SP500": "^GSPC",
        "VIX": "^VIX",
        "DXY": "DX-Y.NYB",
        "US10Y": "^TNX",
        "BTC": "BTC-USD",
        "QQQ": "QQQ",
    }
    result = {}
    for key, sym in symbols.items():
        try:
            hist = yf.Ticker(sym).history(period="1mo", interval="1d")
            if hist is not None and not hist.empty:
                closes = hist["Close"].dropna()
                if len(closes) >= 2:
                    last = float(closes.iloc[-1])
                    prev = float(closes.iloc[-2])
                    chg_pct = (last / prev - 1) * 100 if prev else 0.0
                    result[key] = {"price": last, "chg_pct": chg_pct}
                    continue
            result[key] = {"price": np.nan, "chg_pct": 0.0}
        except Exception:
            result[key] = {"price": np.nan, "chg_pct": 0.0}
    return result

# ---------------------------------------------------------
# 3. 기술적 지표 계산 엔진 (순수 pandas/numpy)
# ---------------------------------------------------------
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    close, high, low = d["Close"], d["High"], d["Low"]

    d["MA5"] = close.rolling(5).mean()
    d["MA20"] = close.rolling(20).mean()
    d["MA60"] = close.rolling(60).mean()
    d["MA100"] = close.rolling(100).mean()

    std20 = close.rolling(20).std()
    d["BB_MID"] = d["MA20"]
    d["BB_UPPER"] = d["MA20"] + 2 * std20
    d["BB_LOWER"] = d["MA20"] - 2 * std20
    bb_width = (d["BB_UPPER"] - d["BB_LOWER"]).replace(0, np.nan)
    d["PCT_B"] = (close - d["BB_LOWER"]) / bb_width * 100

    low14 = low.rolling(14).min()
    high14 = high.rolling(14).max()
    fast_k = (close - low14) / (high14 - low14).replace(0, np.nan) * 100
    d["STOCH_K"] = fast_k.rolling(3).mean()

    tp = (high + low + close) / 3
    sma_tp = tp.rolling(20).mean()
    mad = tp.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    d["CCI"] = (tp - sma_tp) / (0.015 * mad.replace(0, np.nan))

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    d["RSI"] = 100 - (100 / (1 + rs))

    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()

    d["HIGH20"] = high.rolling(20).max()
    d["LOW20"] = low.rolling(20).min()
    d["POS20"] = (close - d["LOW20"]) / (d["HIGH20"] - d["LOW20"]).replace(0, np.nan) * 100

    raw_panic = (
        (d["PCT_B"] <= 2)
        & (d["STOCH_K"] <= 15)
        & (d["CCI"] <= -130)
        & (d["RSI"] <= 28)
        & (d["POS20"] <= 15)
    )
    # 5봉 쿨다운 적용 (글자 겹침 방지)
    filtered_panic = []
    last_idx = -999
    for i, flag in enumerate(raw_panic.values):
        if flag and (i - last_idx) >= 5:
            filtered_panic.append(True)
            last_idx = i
        else:
            filtered_panic.append(False)
    d["PANIC_SIGNAL"] = filtered_panic
    return d


def calc_weekly_20ma(df: pd.DataFrame):
    w = df.resample("W-FRI").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    ).dropna()
    w["WMA20"] = w["Close"].rolling(20).mean()
    if len(w) < 25 or pd.isna(w["WMA20"].iloc[-1]):
        return np.nan, np.nan
    cur_wma = float(w["WMA20"].iloc[-1])
    prev_wma = float(w["WMA20"].iloc[-5])
    slope = (cur_wma / prev_wma - 1) * 100 if prev_wma else 0.0
    return cur_wma, slope


def evaluate_macro(macro: dict):
    vix = macro["VIX"]["price"]
    dxy = macro["DXY"]["price"]
    us10y = macro["US10Y"]["price"]
    btc = macro["BTC"]["price"]

    warnings = 0
    if not np.isnan(vix) and vix >= 22:
        warnings += 1
    if not np.isnan(dxy) and dxy >= 106:
        warnings += 1
    if not np.isnan(us10y) and us10y >= 4.5:
        warnings += 1
    if not np.isnan(macro["NASDAQ"]["chg_pct"]) and macro["NASDAQ"]["chg_pct"] <= -1.5:
        warnings += 1

    recoveries = 0
    if not np.isnan(vix) and vix < 18:
        recoveries += 1
    if not np.isnan(dxy) and dxy < 104:
        recoveries += 1
    if not np.isnan(us10y) and us10y < 4.5:
        recoveries += 1

    return warnings, recoveries, vix, dxy, us10y, btc

# ---------------------------------------------------------
# 4. 상단 종목 선택 & 빠른 버튼 (미국 + 한국)
# ---------------------------------------------------------
if "ticker" not in st.session_state:
    st.session_state["ticker"] = "GOOGL"

top_c1, top_c2, top_c3 = st.columns([3.2, 4.8, 2])
with top_c1:
    st.markdown("<div style='font-size:24px; font-weight:800; padding-top:4px;'>🧭 투자 나침반 · 실시간</div>", unsafe_allow_html=True)
with top_c2:
    ticker_input = st.text_input(
        "티커 입력",
        value=st.session_state["ticker"],
        label_visibility="collapsed",
        placeholder="티커 입력 (예: GOOGL, NVDA, 005930.KS)",
    ).strip().upper()
    if ticker_input:
        st.session_state["ticker"] = ticker_input
with top_c3:
    if st.button("🔄 실시간 새로고침", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

st.markdown("<div class='section-tag'>🇺🇸 미국 핵심 종목</div>", unsafe_allow_html=True)
us_tickers = ["GOOGL", "NVDA", "AAPL", "MSFT", "TSM", "LLY", "MA", "PLTR", "RKLB", "SPYM"]
us_cols = st.columns(len(us_tickers))
for idx, qt in enumerate(us_tickers):
    if us_cols[idx].button(qt, key=f"us_{qt}", use_container_width=True):
        st.session_state["ticker"] = qt
        st.rerun()

st.markdown("<div class='section-tag'>🇰🇷 한국 주요 종목</div>", unsafe_allow_html=True)
kr_tickers = [
    ("삼성전자", "005930.KS"),
    ("SK하이닉스", "000660.KS"),
    ("KB금융", "105560.KS"),
    ("삼성SDS", "018260.KS"),
    ("대한전선", "001440.KS"),
    ("RFHIC", "218410.KQ"),
    ("KODEX 200", "069500.KS"),
    ("코스닥150", "229200.KS"),
]
kr_cols = st.columns(len(kr_tickers))
kr_name_map = {code: name for name, code in kr_tickers}
for idx, (label, code) in enumerate(kr_tickers):
    if kr_cols[idx].button(label, key=f"kr_{code}", use_container_width=True):
        st.session_state["ticker"] = code
        st.rerun()

symbol = st.session_state["ticker"]
is_krw = symbol.endswith(".KS") or symbol.endswith(".KQ")
fmt_p = (lambda x: f"₩{x:,.0f}") if is_krw else (lambda x: f"${x:,.2f}")
fmt_chg = (lambda x: f"{x:+,.0f}") if is_krw else (lambda x: f"{x:+,.2f}")

with st.spinner(f"{symbol} 및 거시 지표 실시간 불러오는 중..."):
    raw_df, info = fetch_stock_data(symbol)
    macro = fetch_macro_data()

if raw_df is None or len(raw_df) < 105:
    st.error(f"'{symbol}' 데이터를 불러오지 못했거나 상장 기간(100거래일 이상)이 부족합니다. 티커를 확인해 주세요.")
    st.stop()

df = add_indicators(raw_df)
latest = df.iloc[-1]
prev = df.iloc[-2]
cur_price = float(latest["Close"])
prev_price = float(prev["Close"])
chg = cur_price - prev_price
chg_pct = (cur_price / prev_price - 1) * 100

ma100 = float(latest["MA100"])
above_100 = cur_price >= ma100
dist_100 = (cur_price / ma100 - 1) * 100
wma20, wma20_slope = calc_weekly_20ma(raw_df)
atr = float(latest["ATR"])
atr_pct = (atr / cur_price) * 100

pct_b = float(latest["PCT_B"])
stoch_k = float(latest["STOCH_K"])
cci = float(latest["CCI"])
rsi = float(latest["RSI"])
pos20 = float(latest["POS20"])

if above_100:
    buy_conds = [pct_b <= 12, stoch_k <= 22, cci <= -100, rsi <= 36]
    mode_label = "상승 추세 구간 — 눌림 4/4"
else:
    buy_conds = [pct_b <= 2, stoch_k <= 15, cci <= -130, rsi <= 28]
    mode_label = "하락 추세 구간 — 패닉 매수만"

buy_hit = sum(buy_conds)
sell_conds = [pct_b >= 96, stoch_k >= 88, cci >= 140, rsi >= 75]
sell_hit = sum(sell_conds)

entry1 = min(float(latest["BB_LOWER"]), float(latest["LOW20"]))
entry2 = entry1 * 0.90
stop_loss = entry2 - 0.5 * atr
target1 = max(float(latest["HIGH20"]), cur_price * 1.03)
breakout = float(latest["HIGH20"]) * 1.02

rr_ratio = (target1 - entry1) / max(entry1 - stop_loss, 0.01)

macro_warn, macro_rec, vix, dxy, us10y, btc = evaluate_macro(macro)
score = 50
score += 12 if above_100 else -12
score += buy_hit * 8
score -= sell_hit * 10
score -= macro_warn * 7
score += macro_rec * 5
score = int(np.clip(score, 0, 100))

if macro_warn >= 2 and not above_100 and buy_hit < 4:
    verdict_title = "관망 · 현금 사수"
    verdict_sub = f"탈출 {macro_warn}단계 — 물타기 금지"
    verdict_color = "#fbbf24"
    rec_weight = "≤15%"
elif buy_hit == 4 and pos20 <= 15:
    verdict_title = "극단 분할 매수 고려"
    verdict_sub = f"{'눌림' if above_100 else '찐공포'} 4/4 조건 충족"
    verdict_color = "#34d399"
    rec_weight = "≤20%"
elif sell_hit >= 3:
    verdict_title = "분할 익절 · 과열 경계"
    verdict_sub = f"매도 과열 {sell_hit}/4 충족"
    verdict_color = "#f87171"
    rec_weight = "비중 축소"
elif above_100:
    verdict_title = "추세 보유 · 눌림 대기"
    verdict_sub = "100일선 상회 · 추격 매수 자제"
    verdict_color = "#60a5fa"
    rec_weight = "≤25%"
else:
    verdict_title = "하락 추세 · 관망"
    verdict_sub = f"패닉 조건 {buy_hit}/4 — 진입 대기"
    verdict_color = "#fbbf24"
    rec_weight = "≤15%"

# ---------------------------------------------------------
# 5. 섹션 1: 3초 판단 & 종목 헤더 (모바일 2x2 반응형)
# ---------------------------------------------------------
stock_name = kr_name_map.get(symbol) or info.get("shortName") or symbol
c_left, c_right = st.columns([1.25, 1])

with c_left:
    st.markdown(f"""
    <div class="card">
        <div style="display:flex; justify-content:space-between; align-items:flex-start;">
            <div>
                <div class="muted">3초 판단 · {stock_name} ({symbol})</div>
                <div class="title-lg" style="color:{verdict_color}; margin-top:2px;">{verdict_title}</div>
                <div class="muted" style="margin-top:4px;">{verdict_sub}</div>
            </div>
            <div style="text-align:right;">
                <span style="font-size:34px; font-weight:800; color:#f8fafc;">{score}</span><span class="muted">/100</span>
                <div class="muted">매수 {buy_hit}/4 · 매도 {sell_hit}/4</div>
            </div>
        </div>
        <div style="margin-top:10px;">
            <span class="badge {'b-red' if macro_warn >= 2 else 'b-gold' if macro_warn == 1 else 'b-green'}">탈출 {macro_warn}/4 경고</span>
            <span class="badge {'b-green' if macro_rec >= 2 else 'b-gray'}">회복 {macro_rec}/3</span>
            <span class="badge {'b-green' if above_100 else 'b-red'}">100일선 {dist_100:+.1f}%</span>
        </div>
        <div class="grid-4">
            <div class="sub-card">
                <div class="muted">1차 진입가</div>
                <div style="font-size:18px; font-weight:700;">{fmt_p(entry1)}</div>
                <div class="muted">{(entry1/cur_price-1)*100:+.1f}%</div>
            </div>
            <div class="sub-card">
                <div class="muted">최종 손절가</div>
                <div style="font-size:18px; font-weight:700; color:#f87171;">{fmt_p(stop_loss)}</div>
                <div class="muted">{(stop_loss/cur_price-1)*100:+.1f}%</div>
            </div>
            <div class="sub-card">
                <div class="muted">1차 목표가</div>
                <div style="font-size:18px; font-weight:700; color:#34d399;">{fmt_p(target1)}</div>
                <div class="muted">손익비 1:{rr_ratio:.1f}</div>
            </div>
            <div class="sub-card">
                <div class="muted">권장 비중</div>
                <div style="font-size:18px; font-weight:700;">{rec_weight}</div>
                <div class="muted">ATR {atr_pct:.1f}%</div>
            </div>
        </div>
        <div class="warn-box">
            <b>{'눌림 대기 구간' if above_100 else '물타기 금지'}</b> — 100일선({fmt_p(ma100)}) {'위' if above_100 else '아래'}에 위치합니다.
            {mode_label} 기준 현재 <b>{buy_hit}/4</b> 충족 · 20봉 위치 하위 <b>{pos20:.0f}%</b>.
        </div>
    </div>
    """, unsafe_allow_html=True)

with c_right:
    chg_color = "#f87171" if chg < 0 else "#34d399"
    arrow = "▼" if chg < 0 else "▲"
    vol_str = f"{latest['Volume']/1e6:.2f}M" if latest["Volume"] >= 1e6 else f"{latest['Volume']/1e3:.1f}K"
    st.markdown(f"""
    <div class="card">
        <div style="display:flex; justify-content:space-between; align-items:center;">
            <div>
                <span style="font-size:20px; font-weight:800;">{stock_name}</span>
                <span class="badge b-blue" style="margin-left:8px;">{symbol}</span>
            </div>
            <div class="muted">기준일 {df.index[-1].strftime('%Y-%m-%d')}</div>
        </div>
        <div style="margin-top:10px;">
            <span class="price-xl" style="color:#60a5fa;">{fmt_p(cur_price)}</span>
            <span style="color:{chg_color}; font-size:16px; font-weight:700; margin-left:10px;">
                {arrow} {fmt_chg(chg)} ({chg_pct:+.2f}%)
            </span>
        </div>
        <div class="muted" style="margin-top:2px;">전일 종가 {fmt_p(prev_price)}</div>
        <div class="grid-4">
            <div class="sub-card"><div class="muted">시가</div><b>{fmt_p(latest['Open'])}</b></div>
            <div class="sub-card"><div class="muted">고가</div><b>{fmt_p(latest['High'])}</b></div>
            <div class="sub-card"><div class="muted">저가</div><b>{fmt_p(latest['Low'])}</b></div>
            <div class="sub-card"><div class="muted">거래량</div><b>{vol_str}</b></div>
        </div>
        <div style="margin-top:14px; font-size:13px; color:#cbd5e1;">
            🎯 <b>어디서 매수하나</b>: 1차 <b style="color:#34d399;">{fmt_p(entry1)}</b> ({(entry1/cur_price-1)*100:+.1f}%) ·
            2차 바닥 <b style="color:#34d399;">{fmt_p(entry2)}</b> ({(entry2/cur_price-1)*100:+.1f}%) ·
            상단 돌파 <b style="color:#60a5fa;">{fmt_p(breakout)}</b>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ---------------------------------------------------------
# 6. 섹션 2: 인터랙티브 캔들 + RSI 차트 (터치 고정 & 고대비)
# ---------------------------------------------------------
ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.2, 1.2, 2.2, 1.2])
with ctrl1:
    tf = st.radio("봉 단위", ["일봉", "주봉", "월봉"], horizontal=True)
with ctrl2:
    period_bars = st.selectbox("표시 봉 수", [60, 120, 250, 500, 750], index=1)
with ctrl3:
    overlays = st.multiselect(
        "차트 표시",
        ["이동평균", "볼린저", "기준선", "패닉신호"],
        default=["이동평균", "볼린저", "기준선", "패닉신호"],
    )
with ctrl4:
    use_log = st.checkbox("로그 차트", value=False)

if tf == "주봉":
    plot_df = add_indicators(
        raw_df.resample("W-FRI").agg(
            {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
        ).dropna()
    )
elif tf == "월봉":
    plot_df = add_indicators(
        raw_df.resample("ME").agg(
            {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
        ).dropna()
    )
else:
    plot_df = df

view = plot_df.tail(period_bars)

fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.07,
    row_heights=[0.74, 0.26],
)

fig.add_trace(
    go.Candlestick(
        x=view.index,
        open=view["Open"],
        high=view["High"],
        low=view["Low"],
        close=view["Close"],
        increasing_line_color="#ef4444",
        decreasing_line_color="#3b82f6",
        name="가격",
    ),
    row=1,
    col=1,
)

if "볼린저" in overlays:
    fig.add_trace(
        go.Scatter(x=view.index, y=view["BB_UPPER"], line=dict(color="rgba(148,163,184,0.45)", width=1), name="BB 상단"),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=view.index, y=view["BB_LOWER"],
            line=dict(color="rgba(148,163,184,0.45)", width=1),
            fill="tonexty", fillcolor="rgba(148,163,184,0.08)", name="BB 하단",
        ),
        row=1, col=1,
    )

if "이동평균" in overlays:
    fig.add_trace(go.Scatter(x=view.index, y=view["MA5"], line=dict(color="#f59e0b", width=1.2), name="MA5"), row=1, col=1)
    fig.add_trace(go.Scatter(x=view.index, y=view["MA20"], line=dict(color="#22d3ee", width=1.4), name="MA20"), row=1, col=1)
    fig.add_trace(go.Scatter(x=view.index, y=view["MA60"], line=dict(color="#a855f7", width=1.5), name="MA60"), row=1, col=1)
    fig.add_trace(go.Scatter(x=view.index, y=view["MA100"], line=dict(color="#f1f5f9", width=1.4, dash="dot"), name="MA100"), row=1, col=1)

# 기준선 (글자 겹침 방지: 위치 분산 + 밝은 색 + 반투명 배경)
if "기준선" in overlays and tf == "일봉":
    fig.add_hline(
        y=breakout, line_dash="dash", line_color="#22d3ee",
        annotation_text=f"돌파 {fmt_p(breakout)}",
        annotation_position="top left",
        annotation_font=dict(color="#38bdf8", size=11),
        annotation_bgcolor="rgba(11,16,27,0.78)",
        row=1, col=1,
    )
    fig.add_hline(
        y=target1, line_dash="dash", line_color="#f59e0b",
        annotation_text=f"익절 {fmt_p(target1)}",
        annotation_position="bottom right",
        annotation_font=dict(color="#fbbf24", size=11),
        annotation_bgcolor="rgba(11,16,27,0.78)",
        row=1, col=1,
    )
    fig.add_hline(
        y=entry1, line_dash="dot", line_color="#10b981",
        annotation_text=f"지지 {fmt_p(entry1)}",
        annotation_position="top right",
        annotation_font=dict(color="#34d399", size=11),
        annotation_bgcolor="rgba(11,16,27,0.78)",
        row=1, col=1,
    )

if "패닉신호" in overlays:
    sig_pts = view[view["PANIC_SIGNAL"]]
    if not sig_pts.empty:
        fig.add_trace(
            go.Scatter(
                x=sig_pts.index,
                y=sig_pts["Low"] * 0.985,
                mode="markers+text",
                marker=dict(symbol="triangle-up", size=11, color="#10b981"),
                text=["패닉"] * len(sig_pts),
                textposition="bottom center",
                textfont=dict(color="#34d399", size=11),
                name="매수(패닉)",
            ),
            row=1, col=1,
        )

fig.add_trace(
    go.Scatter(x=view.index, y=view["RSI"], line=dict(color="#fbbf24", width=1.6), name="RSI 14"),
    row=2, col=1,
)
fig.add_hline(y=70, line_dash="dash", line_color="rgba(248,113,113,0.7)", row=2, col=1)
fig.add_hline(y=30, line_dash="dash", line_color="rgba(96,165,250,0.7)", row=2, col=1)

fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="#131b2b",
    plot_bgcolor="#0e1525",
    font=dict(color="#e2e8f0", size=11),
    height=540,
    margin=dict(l=10, r=10, t=42, b=10),
    xaxis_rangeslider_visible=False,
    dragmode=False,
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="left",
        x=0,
        font=dict(color="#e2e8f0", size=11),
    ),
)

# 축 고정(모바일 스크롤 방해 제거) 및 밝은 눈금 색
fig.update_xaxes(fixedrange=True, tickfont=dict(color="#cbd5e1"), gridcolor="rgba(148,163,184,0.12)")
fig.update_yaxes(fixedrange=True, tickfont=dict(color="#cbd5e1"), gridcolor="rgba(148,163,184,0.12)")
if use_log:
    fig.update_yaxes(type="log", row=1, col=1)
fig.update_yaxes(range=[0, 100], row=2, col=1)

st.plotly_chart(
    fig,
    use_container_width=True,
    config={"displayModeBar": False, "scrollZoom": False},
)

# ---------------------------------------------------------
# 7. 섹션 3: 매수·매도 찐공포 기준 & 주봉 20주선 필터
# ---------------------------------------------------------
m_col1, m_col2 = st.columns(2)

with m_col1:
    st.markdown(f"""
    <div class="card">
        <div style="display:flex; justify-content:space-between;">
            <b>매수 · 매도 기준 (찐공포 참고용)</b>
            <span class="muted">{mode_label}</span>
        </div>
        <div style="margin-top:12px;">
            <span class="badge {'b-green' if buy_conds[0] else 'b-gray'}">볼린저 %B: {pct_b:.1f}</span>
            <span class="badge {'b-green' if buy_conds[1] else 'b-gray'}">스토캐스틱 %K: {stoch_k:.1f}</span>
            <span class="badge {'b-green' if buy_conds[2] else 'b-gray'}">CCI: {cci:.0f}</span>
            <span class="badge {'b-green' if buy_conds[3] else 'b-gray'}">RSI: {rsi:.1f}</span>
        </div>
        <div class="muted" style="margin-top:10px; line-height:1.6;">
            • 100일선 위 = 눌림 4/4 (%B≤12 · %K≤22 · CCI≤-100 · RSI≤36)<br>
            • 100일선 아래 = 패닉 4/4 (%B≤2 · %K≤15 · CCI≤-130 · RSI≤28) + 20봉 하위 15%<br>
            • 매도 과열 (3/4 이상): %B≥96 · %K≥88 · CCI≥+140 · RSI≥75 (현재 {sell_hit}/4)
        </div>
    </div>
    """, unsafe_allow_html=True)

with m_col2:
    w_dist = (cur_price / wma20 - 1) * 100 if not np.isnan(wma20) else 0.0
    w_ok = (not np.isnan(wma20)) and (cur_price >= wma20)
    st.markdown(f"""
    <div class="card">
        <div style="display:flex; justify-content:space-between;">
            <b>{'▲ 주봉 20주선 상회 · 추세 유효' if w_ok else '▼ 주봉 20주선 하회 · 추세매수 금지'}</b>
            <span class="badge {'b-green' if w_ok else 'b-red'}">20주선 {fmt_p(wma20) if not np.isnan(wma20) else '-'} ({w_dist:+.1f}%)</span>
        </div>
        <div class="muted" style="margin-top:12px; line-height:1.65;">
            • 주봉 20주선 4주 기울기: <b style="color:{'#34d399' if wma20_slope >= 0 else '#f87171'};">{wma20_slope:+.2f}%</b><br>
            • {'중기 상승 추세 유지 중 — 눌림목 분할 접근 가능' if w_ok else '골든크로스·추세 반등 매수 금지, 극단 4/4 동시 충족 시에만 분할 접근'}
        </div>
    </div>
    """, unsafe_allow_html=True)

# ---------------------------------------------------------
# 8. 섹션 4: 시장 환경 · 거시 방어 프레임
# ---------------------------------------------------------
st.markdown("#### 🌐 시장 환경 · 거시 방어 프레임")

idx_cols = st.columns(4)
for col, (label, key) in zip(
    idx_cols,
    [("코스피 (KR)", "KOSPI"), ("코스닥 (KR)", "KOSDAQ"), ("나스닥 종합 (US)", "NASDAQ"), ("S&P 500 (US)", "SP500")],
):
    val = macro[key]["price"]
    pct = macro[key]["chg_pct"]
    c_hex = "#ef4444" if pct >= 0 else "#3b82f6"
    val_txt = f"{val:,.2f}" if not np.isnan(val) else "데이터 대기"
    pct_txt = f"({pct:+.2f}%)" if not np.isnan(val) else ""
    col.markdown(f"""
    <div class="sub-card">
        <div class="muted">{label}</div>
        <div style="font-size:20px; font-weight:800; color:{c_hex};">
            {val_txt}
            <span style="font-size:13px;">{pct_txt}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

mac_cols = st.columns(4)
macro_cards = [
    ("VIX (변동성)", f"{vix:.2f}" if not np.isnan(vix) else "-", "안정 (<18)" if vix < 18 else "경계 (≥22)" if vix >= 22 else "보통", "b-green" if vix < 18 else "b-red" if vix >= 22 else "b-gold"),
    ("달러인덱스 (DXY)", f"{dxy:.2f}" if not np.isnan(dxy) else "-", "106 저항 돌파" if dxy >= 106 else "안정 구간", "b-red" if dxy >= 106 else "b-green"),
    ("미 10년물 금리", f"{us10y:.3f}%" if not np.isnan(us10y) else "-", "긴축 압박 (≥4.5%)" if us10y >= 4.5 else "안정 구간", "b-red" if us10y >= 4.5 else "b-green"),
    ("비트코인 (USD)", f"${btc:,.0f}" if not np.isnan(btc) else "-", f"{macro['BTC']['chg_pct']:+.2f}%", "b-blue"),
]
for col, (title, val_str, status, b_cls) in zip(mac_cols, macro_cards):
    col.markdown(f"""
    <div class="sub-card">
        <div style="display:flex; justify-content:space-between; align-items:center;">
            <span class="muted">{title}</span>
            <span class="badge {b_cls}">{status}</span>
        </div>
        <div style="font-size:22px; font-weight:800; margin-top:6px;">{val_str}</div>
    </div>
    """, unsafe_allow_html=True)

st.caption(f"마지막 업데이트: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} · 데이터 출처: Yahoo Finance (지연 시세 포함 가능)")
