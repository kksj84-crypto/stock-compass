import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime

# ---------------------------------------------------------
# 1. 페이지 설정 및 반응형 다크모드 CSS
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
    .tier-card {
        background-color: #182235;
        border: 1px solid #263550;
        border-radius: 10px;
        padding: 12px 14px;
        text-align: center;
    }
    .tier-reached {
        background-color: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.55);
    }
    .signal-bar {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 8px;
        margin-bottom: 14px;
    }
    .signal-pill {
        background-color: #0f172a;
        border: 1px solid #263550;
        border-radius: 10px;
        padding: 8px 10px;
        text-align: center;
        font-size: 13px;
        font-weight: 700;
    }
    .signal-label {
        color: #94a3b8;
        font-size: 11px;
        font-weight: 600;
        margin-bottom: 2px;
    }
    .grid-4 {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 10px;
        margin-top: 14px;
    }
    .grid-5 {
        display: grid;
        grid-template-columns: repeat(5, 1fr);
        gap: 10px;
        margin-top: 12px;
    }
    @media (max-width: 768px) {
        .grid-4 {
            grid-template-columns: repeat(2, 1fr);
            gap: 8px;
        }
        .grid-5 {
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
# 2. 관심 종목 리스트 및 데이터 수집 함수 (5분 캐시)
# ---------------------------------------------------------
US_TICKERS = ["GOOGL", "NVDA", "AAPL", "MSFT", "TSM", "LLY", "MA", "PLTR", "RKLB", "SPYM"]
KR_TICKERS = [
    ("삼성전자", "005930.KS"),
    ("SK하이닉스", "000660.KS"),
    ("KB금융", "105560.KS"),
    ("삼성SDS", "018260.KS"),
    ("대한전선", "001440.KS"),
    ("RFHIC", "218410.KQ"),
    ("KODEX 200", "069500.KS"),
    ("코스닥150", "229200.KS"),
]
KR_NAME_MAP = {code: name for name, code in KR_TICKERS}
TIERS = [(-15, "1단계"), (-25, "2단계"), (-35, "3단계"), (-45, "4단계"), (-55, "5단계")]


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
def fetch_batch_stock_data(tickers: tuple):
    data = yf.download(
        list(tickers),
        period="2y",
        interval="1d",
        group_by="ticker",
        auto_adjust=False,
        threads=True,
        progress=False,
    )
    result = {}
    if data is None or data.empty:
        return result

    req_cols = ["Open", "High", "Low", "Close", "Volume"]
    is_multi = isinstance(data.columns, pd.MultiIndex)

    for t in tickers:
        try:
            if is_multi:
                if t not in data.columns.get_level_values(0):
                    continue
                sub = data[t]
            else:
                sub = data
            if not all(c in sub.columns for c in req_cols):
                continue
            sub = sub[req_cols].dropna()
            if sub.index.tz is not None:
                sub.index = sub.index.tz_localize(None)
            if len(sub) >= 105:
                result[t] = sub
        except Exception:
            continue
    return result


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
        "USDKRW": "KRW=X",
        "GOLD": "GC=F",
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
# 3. 기술적 지표 계산 및 통합 분석 엔진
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
    usdkrw = macro["USDKRW"]["price"]
    gold = macro["GOLD"]["price"]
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

    return warnings, recoveries, vix, dxy, us10y, usdkrw, gold, btc


def analyze_stock(raw_df: pd.DataFrame, macro_warn: int, macro_rec: int) -> dict:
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
    w_ok = (not np.isnan(wma20)) and (cur_price >= wma20)
    atr = float(latest["ATR"])
    atr_pct = (atr / cur_price) * 100

    pct_b = float(latest["PCT_B"])
    stoch_k = float(latest["STOCH_K"])
    cci = float(latest["CCI"])
    rsi = float(latest["RSI"])
    pos20 = float(latest["POS20"])

    high52 = float(raw_df["Close"].tail(252).max())
    dd52 = (cur_price / high52 - 1) * 100 if high52 else 0.0

    reached_cnt = sum(1 for pct_drop, _ in TIERS if cur_price <= high52 * (1 + pct_drop / 100))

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

    if buy_hit >= 3 or rsi <= 32:
        sig_short, col_short = "🟢 매수", "#34d399"
    elif sell_hit >= 3 or rsi >= 72:
        sig_short, col_short = "🔴 과열", "#f87171"
    else:
        sig_short, col_short = "🟡 대기", "#fbbf24"

    if above_100 and buy_hit >= 3:
        sig_mid, col_mid = "🟢 매수", "#34d399"
    elif not above_100 and macro_warn >= 2:
        sig_mid, col_mid = "🔴 경계", "#f87171"
    elif above_100:
        sig_mid, col_mid = "🟡 보유", "#fbbf24"
    else:
        sig_mid, col_mid = "🟡 관망", "#fbbf24"

    if (buy_hit == 4 and pos20 <= 15) or dd52 <= -20:
        sig_long, col_long = "🟢 분할매수", "#34d399"
    elif above_100 or w_ok:
        sig_long, col_long = "🟢 보유", "#34d399"
    elif macro_warn >= 2 and not above_100:
        sig_long, col_long = "🔴 경계", "#f87171"
    else:
        sig_long, col_long = "🟡 관망", "#fbbf24"

    return {
        "df": df,
        "latest": latest,
        "cur_price": cur_price,
        "prev_price": prev_price,
        "chg": chg,
        "chg_pct": chg_pct,
        "ma100": ma100,
        "above_100": above_100,
        "dist_100": dist_100,
        "wma20": wma20,
        "wma20_slope": wma20_slope,
        "w_ok": w_ok,
        "atr": atr,
        "atr_pct": atr_pct,
        "pct_b": pct_b,
        "stoch_k": stoch_k,
        "cci": cci,
        "rsi": rsi,
        "pos20": pos20,
        "high52": high52,
        "dd52": dd52,
        "reached_cnt": reached_cnt,
        "buy_conds": buy_conds,
        "mode_label": mode_label,
        "buy_hit": buy_hit,
        "sell_hit": sell_hit,
        "entry1": entry1,
        "entry2": entry2,
        "stop_loss": stop_loss,
        "target1": target1,
        "breakout": breakout,
        "rr_ratio": rr_ratio,
        "score": score,
        "verdict_title": verdict_title,
        "verdict_sub": verdict_sub,
        "verdict_color": verdict_color,
        "rec_weight": rec_weight,
        "sig_short": sig_short,
        "col_short": col_short,
        "sig_mid": sig_mid,
        "col_mid": col_mid,
        "sig_long": sig_long,
        "col_long": col_long,
    }


# ---------------------------------------------------------
# 4. 상단 공통 헤더 & 거시 데이터 로드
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

macro = fetch_macro_data()
macro_warn, macro_rec, vix, dxy, us10y, usdkrw, gold, btc = evaluate_macro(macro)

tab_detail, tab_scanner = st.tabs(["📊 단일 종목 분석", "📡 관심 종목 스캐너"])

# =========================================================
# TAB 1: 단일 종목 분석
# =========================================================
with tab_detail:
    st.markdown("<div class='section-tag'>🇺🇸 미국 핵심 종목</div>", unsafe_allow_html=True)
    us_cols = st.columns(len(US_TICKERS))
    for idx, qt in enumerate(US_TICKERS):
        if us_cols[idx].button(qt, key=f"us_{qt}", use_container_width=True):
            st.session_state["ticker"] = qt
            st.rerun()

    st.markdown("<div class='section-tag'>🇰🇷 한국 주요 종목</div>", unsafe_allow_html=True)
    kr_cols = st.columns(len(KR_TICKERS))
    for idx, (label, code) in enumerate(KR_TICKERS):
        if kr_cols[idx].button(label, key=f"kr_{code}", use_container_width=True):
            st.session_state["ticker"] = code
            st.rerun()

    symbol = st.session_state["ticker"]
    is_krw = symbol.endswith(".KS") or symbol.endswith(".KQ")
    fmt_p = (lambda x: f"₩{x:,.0f}") if is_krw else (lambda x: f"${x:,.2f}")
    fmt_chg = (lambda x: f"{x:+,.0f}") if is_krw else (lambda x: f"{x:+,.2f}")

    with st.spinner(f"{symbol} 데이터 불러오는 중..."):
        raw_df, info = fetch_stock_data(symbol)

    if raw_df is None or len(raw_df) < 105:
        st.error(f"'{symbol}' 데이터를 불러오지 못했거나 상장 기간(100거래일 이상)이 부족합니다. 티커를 확인해 주세요.")
        st.stop()

    res = analyze_stock(raw_df, macro_warn, macro_rec)
    df = res["df"]
    latest = res["latest"]
    cur_price = res["cur_price"]
    prev_price = res["prev_price"]
    chg = res["chg"]
    chg_pct = res["chg_pct"]
    ma100 = res["ma100"]
    above_100 = res["above_100"]
    dist_100 = res["dist_100"]
    wma20 = res["wma20"]
    wma20_slope = res["wma20_slope"]
    w_ok = res["w_ok"]
    atr_pct = res["atr_pct"]
    pct_b = res["pct_b"]
    stoch_k = res["stoch_k"]
    cci = res["cci"]
    rsi = res["rsi"]
    pos20 = res["pos20"]
    high52 = res["high52"]
    dd52 = res["dd52"]
    reached_cnt = res["reached_cnt"]
    buy_conds = res["buy_conds"]
    mode_label = res["mode_label"]
    buy_hit = res["buy_hit"]
    sell_hit = res["sell_hit"]
    entry1 = res["entry1"]
    entry2 = res["entry2"]
    stop_loss = res["stop_loss"]
    target1 = res["target1"]
    breakout = res["breakout"]
    rr_ratio = res["rr_ratio"]
    score = res["score"]
    verdict_title = res["verdict_title"]
    verdict_sub = res["verdict_sub"]
    verdict_color = res["verdict_color"]
    rec_weight = res["rec_weight"]
    sig_short, col_short = res["sig_short"], res["col_short"]
    sig_mid, col_mid = res["sig_mid"], res["col_mid"]
    sig_long, col_long = res["sig_long"], res["col_long"]

    # 섹션 1: 3초 판단 & 종목 헤더
    stock_name = KR_NAME_MAP.get(symbol) or info.get("shortName") or symbol
    c_left, c_right = st.columns([1.25, 1])

    with c_left:
        st.markdown(f"""
        <div class="card">
            <div class="signal-bar">
                <div class="signal-pill">
                    <div class="signal-label">단기 (며칠~주)</div>
                    <div style="color:{col_short};">{sig_short}</div>
                </div>
                <div class="signal-pill">
                    <div class="signal-label">중기 (주~개월)</div>
                    <div style="color:{col_mid};">{sig_mid}</div>
                </div>
                <div class="signal-pill">
                    <div class="signal-label">장기 (1년+)</div>
                    <div style="color:{col_long};">{sig_long}</div>
                </div>
            </div>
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
            <div class="muted" style="margin-top:2px;">전일 종가 {fmt_p(prev_price)} · 52주 고점 대비 {dd52:+.1f}%</div>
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

    # 섹션 1-2: 52주 고점 대비 5단계 분할매수 구간표
    tier_cards_html = ""
    for pct_drop, step_name in TIERS:
        t_price = high52 * (1 + pct_drop / 100)
        gap_pct = (t_price / cur_price - 1) * 100
        is_reached = cur_price <= t_price
        if is_reached:
            card_cls = "tier-card tier-reached"
            status_html = "<span class='badge b-green' style='margin:0;'>✅ 도달</span>"
            gap_txt = f"현재가 기준 {gap_pct:+.1f}%"
        else:
            card_cls = "tier-card"
            status_html = "<span class='badge b-gray' style='margin:0;'>대기</span>"
            gap_txt = f"현재가 대비 {gap_pct:.1f}%"

        tier_cards_html += f"""
        <div class="{card_cls}">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                <span class="muted" style="font-weight:700;">{step_name} ({pct_drop}%)</span>
                {status_html}
            </div>
            <div style="font-size:19px; font-weight:800; color:{'#34d399' if is_reached else '#f8fafc'};">{fmt_p(t_price)}</div>
            <div class="muted" style="font-size:12px; margin-top:4px;">{gap_txt}</div>
        </div>
        """

    st.markdown(f"""
    <div class="card">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px;">
            <div>
                <b>🪜 52주 고점 대비 5단계 분할매수 구간</b>
                <span class="muted" style="margin-left:8px;">52주 종가 고점: <b style="color:#e2e8f0;">{fmt_p(high52)}</b> (현재 {dd52:+.1f}%)</span>
            </div>
            <span class="badge {'b-green' if reached_cnt > 0 else 'b-blue'}">
                {f'현재 {reached_cnt}단계 구간 진입' if reached_cnt > 0 else '1단계(-15%) 대기 중'}
            </span>
        </div>
        <div class="grid-5">
            {tier_cards_html}
        </div>
    </div>
    """, unsafe_allow_html=True)

    # 섹션 2: 인터랙티브 캔들 + RSI 차트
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

    # 섹션 3: 매수·매도 찐공포 기준 & 주봉 20주선 필터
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
    - 100일선 위 = 눌림 4/4 (%B≤12 · %K≤22 · CCI≤-100 · RSI≤36)<br>
    - 100일선 아래 = 패닉 4/4 (%B≤2 · %K≤15 · CCI≤-130 · RSI≤28) + 20봉 하위 15%<br>
    - 매도 과열 (3/4 이상): %B≥96 · %K≥88 · CCI≥+140 · RSI≥75 (현재 {sell_hit}/4)
            </div>
        </div>
        """, unsafe_allow_html=True)

    with m_col2:
        w_dist = (cur_price / wma20 - 1) * 100 if not np.isnan(wma20) else 0.0
        slope_str = f"{wma20_slope:+.2f}%" if not np.isnan(wma20_slope) else "-"
        slope_col = "#34d399" if (not np.isnan(wma20_slope) and wma20_slope >= 0) else "#f87171"
        st.markdown(f"""
        <div class="card">
            <div style="display:flex; justify-content:space-between;">
                <b>{'▲ 주봉 20주선 상회 · 추세 유효' if w_ok else '▼ 주봉 20주선 하회 · 추세매수 금지'}</b>
                <span class="badge {'b-green' if w_ok else 'b-red'}">20주선 {fmt_p(wma20) if not np.isnan(wma20) else '-'} ({w_dist:+.1f}%)</span>
            </div>
            <div class="muted" style="margin-top:12px; line-height:1.65;">
    - 주봉 20주선 4주 기울기: <b style="color:{slope_col};">{slope_str}</b><br>
    - {'중기 상승 추세 유지 중 — 눌림목 분할 접근 가능' if w_ok else '골든크로스·추세 반등 매수 금지, 극단 4/4 동시 충족 시에만 분할 접근'}
            </div>
        </div>
        """, unsafe_allow_html=True)

    # 섹션 4: 시장 환경 · 거시 방어 프레임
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

    if np.isnan(vix):
        vix_st, vix_cls = "데이터 대기", "b-gray"
    elif vix < 18:
        vix_st, vix_cls = "안정 (<18)", "b-green"
    elif vix >= 22:
        vix_st, vix_cls = "경계 (≥22)", "b-red"
    else:
        vix_st, vix_cls = "보통", "b-gold"

    if np.isnan(dxy):
        dxy_st, dxy_cls = "데이터 대기", "b-gray"
    elif dxy >= 106:
        dxy_st, dxy_cls = "106 돌파", "b-red"
    else:
        dxy_st, dxy_cls = "안정 구간", "b-green"

    if np.isnan(us10y):
        us10y_st, us10y_cls = "데이터 대기", "b-gray"
    elif us10y >= 4.5:
        us10y_st, us10y_cls = "긴축 (≥4.5%)", "b-red"
    else:
        us10y_st, us10y_cls = "안정 구간", "b-green"

    if np.isnan(usdkrw):
        fx_st, fx_cls = "데이터 대기", "b-gray"
    elif usdkrw >= 1450:
        fx_st, fx_cls = "고환율 경계", "b-red"
    elif usdkrw >= 1380:
        fx_st, fx_cls = "주의 구간", "b-gold"
    else:
        fx_st, fx_cls = "안정 구간", "b-green"

    gold_val = f"${gold:,.1f}" if not np.isnan(gold) else "-"
    gold_st = f"{macro['GOLD']['chg_pct']:+.2f}%" if not np.isnan(gold) else "데이터 대기"
    gold_cls = "b-gold" if not np.isnan(gold) else "b-gray"

    btc_val = f"${btc:,.0f}" if not np.isnan(btc) else "-"
    btc_st = f"{macro['BTC']['chg_pct']:+.2f}%" if not np.isnan(btc) else "데이터 대기"
    btc_cls = "b-blue" if not np.isnan(btc) else "b-gray"

    macro_row1 = [
        ("VIX (변동성)", f"{vix:.2f}" if not np.isnan(vix) else "-", vix_st, vix_cls),
        ("달러인덱스 (DXY)", f"{dxy:.2f}" if not np.isnan(dxy) else "-", dxy_st, dxy_cls),
        ("미 10년물 금리", f"{us10y:.3f}%" if not np.isnan(us10y) else "-", us10y_st, us10y_cls),
    ]
    macro_row2 = [
        ("원/달러 환율", f"{usdkrw:,.1f}원" if not np.isnan(usdkrw) else "-", fx_st, fx_cls),
        ("국제 금값 (oz)", gold_val, gold_st, gold_cls),
        ("비트코인 (USD)", btc_val, btc_st, btc_cls),
    ]

    for row_items in (macro_row1, macro_row2):
        cols = st.columns(3)
        for col, (title, val_str, status, b_cls) in zip(cols, row_items):
            col.markdown(f"""
            <div class="sub-card" style="margin-bottom:10px;">
                <div style="display:flex; justify-content:space-between; align-items:center; gap:4px;">
                    <span class="muted" style="font-size:12px;">{title}</span>
                    <span class="badge {b_cls}" style="margin:0; font-size:11px; padding:2px 7px;">{status}</span>
                </div>
                <div style="font-size:21px; font-weight:800; margin-top:6px;">{val_str}</div>
            </div>
            """, unsafe_allow_html=True)

# =========================================================
# TAB 2: 전체 관심 종목 신호등 스캐너
# =========================================================
with tab_scanner:
    all_watch = [(t, t, "🇺🇸 미국") for t in US_TICKERS] + [(name, code, "🇰🇷 한국") for name, code in KR_TICKERS]
    all_codes = tuple(code for _, code, _ in all_watch)

    with st.spinner("전체 관심 종목(미국 + 한국) 일괄 스캔 중..."):
        batch_data = fetch_batch_stock_data(all_codes)

    scan_rows = []
    for name, code, mkt in all_watch:
        sub_df = batch_data.get(code)
        if sub_df is None:
            continue
        r = analyze_stock(sub_df, macro_warn, macro_rec)
        kr_flag = code.endswith(".KS") or code.endswith(".KQ")
        p_str = f"₩{r['cur_price']:,.0f}" if kr_flag else f"${r['cur_price']:,.2f}"
        tier_label = f"✅ {r['reached_cnt']}단계 ({TIERS[r['reached_cnt'] - 1][0]}%)" if r["reached_cnt"] > 0 else "대기"

        scan_rows.append({
            "시장": mkt,
            "종목": f"{name} ({code})" if kr_flag else code,
            "티커": code,
            "현재가": p_str,
            "전일대비(%)": round(r["chg_pct"], 2),
            "52주 고점대비(%)": round(r["dd52"], 1),
            "분할매수 단계": tier_label,
            "도달단계수": r["reached_cnt"],
            "매수조건": f"{r['buy_hit']}/4",
            "단기": r["sig_short"],
            "중기": r["sig_mid"],
            "장기": r["sig_long"],
            "점수": r["score"],
        })

    if not scan_rows:
        st.warning("스캔 데이터를 불러오지 못했습니다. 상단의 '🔄 실시간 새로고침'을 눌러 다시 시도해 주세요.")
    else:
        scan_df = pd.DataFrame(scan_rows)

        # 스캐너 상단 요약 카드
        total_cnt = len(scan_df)
        tier_in_cnt = int((scan_df["도달단계수"] > 0).sum())
        short_buy_cnt = int((scan_df["단기"] == "🟢 매수").sum())
        long_buy_cnt = int((scan_df["장기"] == "🟢 분할매수").sum())

        st.markdown(f"""
        <div class="grid-4" style="margin-top:4px; margin-bottom:14px;">
            <div class="sub-card">
                <div class="muted">전체 스캔 종목</div>
                <div style="font-size:24px; font-weight:800;">{total_cnt}개</div>
            </div>
            <div class="sub-card">
                <div class="muted">분할매수 구간 진입 (1단계+)</div>
                <div style="font-size:24px; font-weight:800; color:#34d399;">{tier_in_cnt}개</div>
            </div>
            <div class="sub-card">
                <div class="muted">단기 매수 신호 (🟢)</div>
                <div style="font-size:24px; font-weight:800; color:#60a5fa;">{short_buy_cnt}개</div>
            </div>
            <div class="sub-card">
                <div class="muted">장기 분할매수 신호 (🟢)</div>
                <div style="font-size:24px; font-weight:800; color:#fbbf24;">{long_buy_cnt}개</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # 필터 및 정렬 컨트롤
        f_col1, f_col2 = st.columns([2.2, 1.8])
        with f_col1:
            mkt_filter = st.radio(
                "필터",
                ["전체", "🇺🇸 미국", "🇰🇷 한국", "🔥 분할매수 진입만"],
                horizontal=True,
                label_visibility="collapsed",
            )
        with f_col2:
            sort_opt = st.selectbox(
                "정렬 기준",
                ["기본 순서", "52주 고점 대비 낙폭 큰 순", "종합 점수 높은 순", "전일 대비 하락 큰 순"],
                label_visibility="collapsed",
            )

        filtered = scan_df.copy()
        if mkt_filter == "🇺🇸 미국":
            filtered = filtered[filtered["시장"] == "🇺🇸 미국"]
        elif mkt_filter == "🇰🇷 한국":
            filtered = filtered[filtered["시장"] == "🇰🇷 한국"]
        elif mkt_filter == "🔥 분할매수 진입만":
            filtered = filtered[filtered["도달단계수"] > 0]

        if sort_opt == "52주 고점 대비 낙폭 큰 순":
            filtered = filtered.sort_values("52주 고점대비(%)", ascending=True)
        elif sort_opt == "종합 점수 높은 순":
            filtered = filtered.sort_values("점수", ascending=False)
        elif sort_opt == "전일 대비 하락 큰 순":
            filtered = filtered.sort_values("전일대비(%)", ascending=True)

        display_cols = ["시장", "종목", "현재가", "전일대비(%)", "52주 고점대비(%)", "분할매수 단계", "매수조건", "단기", "중기", "장기", "점수"]

        st.dataframe(
            filtered[display_cols],
            use_container_width=True,
            hide_index=True,
            height=min(680, 42 * len(filtered) + 45),
            column_config={
                "전일대비(%)": st.column_config.NumberColumn("전일대비", format="%+.2f%%"),
                "52주 고점대비(%)": st.column_config.NumberColumn("52주 고점대비", format="%+.1f%%"),
                "점수": st.column_config.ProgressColumn("점수", min_value=0, max_value=100, format="%d"),
            },
        )

        st.caption("💡 표의 열 제목을 눌러 자유롭게 정렬할 수 있습니다. 상세 차트를 보려면 상단 티커 입력창이나 [📊 단일 종목 분석] 탭에서 해당 종목을 선택하세요.")

st.caption(f"마지막 업데이트: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} · 데이터 출처: Yahoo Finance (지연 시세 포함 가능)")
