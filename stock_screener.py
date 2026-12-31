"""국내·미국(S&P500) 주식 검색기: 5일선 돌파 + RSI 상승 + 볼린저밴드 수축

설치:  pip install streamlit finance-datareader plotly pandas
실행:  streamlit run stock_screener.py
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots


def add_indicators(df):
    df = df.copy()
    close = df["Close"]
    df["MA5"] = close.rolling(5).mean()
    mid = close.rolling(20).mean()
    std = close.rolling(20).std(ddof=0)
    df["Upper"], df["Mid"], df["Lower"] = mid + 2 * std, mid, mid - 2 * std
    df["Width"] = (df["Upper"] - df["Lower"]) / mid
    diff = close.diff()
    gain = diff.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    loss = (-diff.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    df["RSI"] = 100 - 100 / (1 + gain / loss)
    return df


def check(df, rsi_days, rsi_max, squeeze_pct,
          use_ma=True, use_rsi=True, use_bb=True, vol_min=0.0, use_early=False, gap_max=8, use_obv=False, score_mode=False, gc_pair=None, gc_days=3, use_long=False, use_macd=False, macd_days=2, use_align=False,
          index_close=None):
    """조건 검색: 모두 만족하면 결과 dict. 점수제: RSI 상한만 거르고 점수를 매김"""
    df = df[df["Volume"] > 0]  # 거래정지일 제외
    if len(df) < 140:
        return None
    df = add_indicators(df)
    prev, last = df.iloc[-2], df.iloc[-1]

    breakout = prev["Close"] <= prev["MA5"] and last["Close"] > last["MA5"]
    rsi = df["RSI"].iloc[-(rsi_days + 1):]
    rsi_up = bool((rsi.diff().dropna() > 0).all()) and last["RSI"] <= rsi_max
    # 돌파 당일에는 밴드가 벌어질 수 있어 '전일' 기준으로 수축 판단
    widths = df["Width"].iloc[-121:-1]
    rank = (widths <= widths.iloc[-1]).mean() * 100

    volume = last["Volume"] / df["Volume"].iloc[-21:-1].mean()  # 직전 20일 평균 대비
    # 상승 초입: 20일선 위 + 20일선이 5일 전보다 상승 + 20일선에서 너무 멀지 않음
    gap = (last["Close"] / last["Mid"] - 1) * 100
    early = 0 < gap <= gap_max and last["Mid"] > df["Mid"].iloc[-6]
    # 상대강도(RS): 주가 / 지수
    rs_ret, rs_strong = None, False
    if index_close is not None:
        rs = (df["Close"] / index_close.reindex(df.index).ffill()).dropna()
        if len(rs) > 60:
            rs_ret = (rs.iloc[-1] / rs.iloc[-61] - 1) * 100
            rs_strong = rs.iloc[-1] > rs.iloc[-50:].mean()
    # 골든크로스 초입: 최근 gc_days 거래일 안에 단기선이 장기선을 상향 돌파하고 지금도 위
    golden = False
    if gc_pair:
        fast = df["Close"].rolling(gc_pair[0]).mean()
        slow = df["Close"].rolling(gc_pair[1]).mean()
        cross = (fast > slow) & (fast.shift() <= slow.shift())
        golden = bool(cross.iloc[-gc_days:].any() and fast.iloc[-1] > slow.iloc[-1])
        if len(gc_pair) == 3:  # 직전: 단기선이 아래 2% 이내에서 간격을 좁히는 중
            gaps = (slow - fast) / slow
            golden = bool(0 <= gaps.iloc[-1] <= 0.02 and gaps.iloc[-1] < gaps.iloc[-4])
    # MACD 상승 전환: 히스토그램이 연속 증가 중이고, 아직 음수이거나 최근 3일 안에 양수 전환
    macd = df["Close"].ewm(span=12, adjust=False).mean() - df["Close"].ewm(span=26, adjust=False).mean()
    hist = macd - macd.ewm(span=9, adjust=False).mean()
    macd_turn = bool((hist.iloc[-(macd_days + 1):].diff().dropna() > 0).all()
                     and (hist.iloc[-4:] <= 0).any())
    # 정배열 근접: 5·20·60일선이 3% 오차 안에서 순서를 갖추고 5일선이 상승
    ma5, ma20, ma60 = (df["Close"].rolling(n).mean() for n in (5, 20, 60))
    aligned = bool(ma5.iloc[-1] >= ma20.iloc[-1] * 0.97 and ma20.iloc[-1] >= ma60.iloc[-1] * 0.97
                   and ma5.iloc[-1] > ma5.iloc[-4] and last["Close"] >= ma20.iloc[-1])
    # 장기 하락 제외: 100일선(약 20주선) 아래면 탈락 (점수순에도 적용)
    if use_long and last["Close"] <= df["Close"].iloc[-100:].mean():
        return None
    extra = {}
    if score_mode:
        if last["RSI"] > rsi_max:
            return None
        checks = [
            ("RS강세", rs_strong, 30),
            ("고점근처", last["Close"] >= df["Close"].iloc[-252:].max() * 0.85, 20),
            ("밴드수축", rank <= squeeze_pct, 20),
            ("20일선상승", last["Close"] > last["Mid"] > df["Mid"].iloc[-6], 10),
            ("5일선돌파", breakout, 10),
            ("거래량증가", volume >= 1.3, 10),
        ]
        if gc_pair:
            checks.append(("골든크로스", golden, 20))
        if use_macd:
            checks.append(("MACD전환", macd_turn, 15))
        if use_align:
            checks.append(("정배열근접", aligned, 15))
        extra = {"점수": sum(w for _, ok, w in checks if ok),
                 "충족조건": ", ".join(n for n, ok, _ in checks if ok)}
        use_early = use_obv = use_ma = use_rsi = use_bb = False
        vol_min = 0.0
    if gc_pair and not score_mode and not golden:
        return None
    if not score_mode and ((use_macd and not macd_turn) or (use_align and not aligned)):
        return None
    if use_early and not early:
        return None
    # OBV: 오른 날 거래량은 더하고 내린 날은 뺀 누적값
    direction = (df["Close"].diff() > 0).astype(int) - (df["Close"].diff() < 0).astype(int)
    obv = (direction * df["Volume"]).cumsum()
    if use_obv and not (obv.iloc[-1] > obv.iloc[-20:].mean() and obv.iloc[-1] > obv.iloc[-6]):
        return None
    if ((use_ma and not breakout) or (use_rsi and not rsi_up)
            or (use_bb and not rank <= squeeze_pct) or volume < vol_min):
        return None
    return {
        **extra,
        "MACD전환": "○" if macd_turn else "-",
        "정배열근접": "○" if aligned else "-",
        "RS 60일(%)": None if rs_ret is None else round(rs_ret, 1),
        "종가": round(float(last["Close"]), 2),
        "등락률(%)": round((last["Close"] / prev["Close"] - 1) * 100, 2),
        "RSI": round(last["RSI"], 1),
        "20일선 이격(%)": round(gap, 1),
        "밴드폭 순위(%)": round(rank, 1),
        "거래량 배수": round(volume, 2),
        "기준일": df.index[-1].strftime("%Y-%m-%d"),
    }


@st.cache_data(ttl=3600, show_spinner=False)
def load_listing(market, top_n):
    import FinanceDataReader as fdr
    if market == US:
        df = fdr.StockListing("S&P500")
        # 야후 표기에 맞춤 (BRKB -> BRK-B)
        df["Code"] = df["Symbol"].replace({"BRKB": "BRK-B", "BFB": "BF-B"}).str.replace(".", "-", regex=False)
        return df.assign(시장="S&P500")[["Code", "Name", "시장"]], True
    markets = ["KOSPI", "KOSDAQ"] if market == "국내 전체" else [market]
    frames = []
    for m in markets:
        try:
            frames.append(fdr.StockListing(m).assign(시장=m))
        except Exception:
            frames.append(fdr.StockListing(f"{m}-DESC").assign(시장=m))
    df = pd.concat(frames, ignore_index=True)
    if "Marcap" in df:
        df = df.sort_values("Marcap", ascending=False)
    return df[["Code", "Name", "시장"]].head(top_n), "Marcap" in df


@st.cache_data(ttl=3600, show_spinner=False)
def load_price(code):
    import FinanceDataReader as fdr
    return fdr.DataReader(code, date.today() - timedelta(days=420))


US = "미국(S&P500)"
INDEX = {"KOSPI": "KS11", "KOSDAQ": "KQ11", "S&P500": "US500"}


def scan_one(row, params, indexes):
    try:
        hit = check(load_price(row.Code), *params, indexes.get(row.시장))
        return ({"종목명": row.Name, "코드": row.Code, "시장": row.시장, **hit} if hit else None), False
    except Exception:
        return None, True


def draw(code):
    df = add_indicators(load_price(code)).tail(120)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
                        row_heights=[0.6, 0.2, 0.2], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(x=df.index, open=df.Open, high=df.High, low=df.Low,
                                 close=df.Close, name="주가",
                                 increasing_line_color="red",
                                 decreasing_line_color="blue"), 1, 1)
    for col, name in [("MA5", "5일선"), ("Upper", "밴드 상단"), ("Mid", "20일선"), ("Lower", "밴드 하단")]:
        fig.add_trace(go.Scatter(x=df.index, y=df[col], name=name, line=dict(width=1)), 1, 1)
    fig.add_trace(go.Scatter(x=df.index, y=df.RSI, name="RSI"), 2, 1)
    fig.add_trace(go.Scatter(x=df.index, y=df.Width * 100, name="밴드폭(%)"), 3, 1)
    fig.update_layout(height=700, xaxis_rangeslider_visible=False, margin=dict(t=20))
    st.plotly_chart(fig)


MACRO = {
    "한국 3년(단기)": "KR3YT=RR", "한국 5년": "KR5YT=RR", "한국 10년": "KR10YT=RR",
    "미국 2년(단기)": "US2YT=RR", "미국 5년": "US5YT=RR", "미국 10년": "US10YT=RR",
    "원/달러": "USD/KRW", "WTI 유가($)": "CL=F",
}


@st.cache_data(ttl=3600, show_spinner=False)
def load_series(symbol):
    import FinanceDataReader as fdr
    s = fdr.DataReader(symbol, date.today() - timedelta(days=370))["Close"].dropna()
    if len(s) < 2:
        raise ValueError("데이터 없음")
    return s


def show_macro():
    data = {}
    for name, symbol in MACRO.items():
        try:
            data[name] = load_series(symbol)
        except Exception:
            pass
    for nation, short in [("한국", "3년"), ("미국", "2년")]:
        a, b = f"{nation} 10년", f"{nation} {short}(단기)"
        if a in data and b in data:
            data[f"{nation} 장단기차(%p)"] = (data[a] - data[b]).dropna()
    names = [*MACRO, "한국 장단기차(%p)", "미국 장단기차(%p)"]
    with st.expander("📊 금리 · 환율 · 유가", expanded=True):
        cols = st.columns(4)
        for i, name in enumerate(names):
            if name in data:
                v = data[name]
                cols[i % 4].metric(name, f"{v.iloc[-1]:,.2f}", f"{v.iloc[-1] - v.iloc[-2]:+,.2f}")
                cols[i % 4].caption(f"{v.index[-1]:%m/%d} 기준")
            else:
                cols[i % 4].metric(name, "-")
        if data:
            pick = st.selectbox("1년 추이", list(data))
            st.line_chart(data[pick])


def main():
    st.set_page_config(page_title="종목 검색기", layout="wide")
    st.title("📈 종목 검색기")
    st.caption("국내 · 미국 | 5일선 돌파 · RSI 상승 · 볼린저밴드 수축 (일봉)")

    show_macro()

    with st.sidebar:
        market = st.selectbox("시장", ["국내 전체", "KOSPI", "KOSDAQ", US])
        mode = st.radio("검색 방식", ["점수순 상위 20", "조건 모두 만족"])
        score_mode = mode == "점수순 상위 20"
        top_n = st.slider("검색 종목 수 (국내만, 시가총액 상위)", 50, 1000, 300, 50)
        rsi_days = st.slider("RSI 연속 상승 일수", 1, 5, 2)
        rsi_max = st.slider("RSI 상한 (과열 제외)", 50, 100, 70)
        squeeze = st.slider("밴드폭: 최근 120일 중 하위 %", 5, 50, 20, 5)
        st.subheader("조건 켜고 끄기")
        if score_mode:
            st.caption("점수순에서는 아래 조건 대신 점수를 씁니다. RSI 상한, 밴드폭 %, 장기 하락 제외는 적용됩니다.")
        use_ma = st.checkbox("5일선 돌파", True)
        use_rsi = st.checkbox("RSI 상승", True)
        use_bb = st.checkbox("볼린저밴드 수축", True)
        vol_min = st.slider("최소 거래량 배수 (0 = 끔)", 0.0, 5.0, 0.0, 0.5)
        use_early = st.checkbox("상승 초입 (20일선 위·상승)", True)
        gap_max = st.slider("20일선에서 최대 이격 %", 3, 20, 8)
        use_obv = st.checkbox("OBV 상승 (매수 거래량 누적)", True)
        gc_options = {"끔": None, "5일·20일선 직전": (5, 20, "pre"), "5일·20일선": (5, 20), "20일·60일선": (20, 60)}
        gc_pair = gc_options[st.selectbox("골든크로스", list(gc_options))]
        gc_days = st.slider("골든크로스 발생 후 며칠 이내", 1, 10, 3)
        use_long = st.checkbox("장기 하락 제외 (100일선 위)", False)
        use_macd = st.checkbox("MACD 상승 전환", False)
        macd_days = st.slider("MACD 막대 연속 개선 일수", 1, 5, 2)
        use_align = st.checkbox("정배열 근접 (5·20·60일선)", False)
        run = st.button("검색 시작", type="primary")

    if run:
        try:
            listing, has_cap = load_listing(market, top_n)
        except Exception as e:
            st.error(f"종목 목록을 불러오지 못했습니다: {e}")
            return
        if not has_cap:
            st.warning("시가총액 정보를 받지 못해 일부 종목은 순서와 무관하게 검색됩니다.")
        params = (rsi_days, rsi_max, squeeze, use_ma, use_rsi, use_bb, vol_min, use_early, gap_max, use_obv, score_mode, gc_pair, gc_days, use_long,
                  use_macd, macd_days, use_align)
        indexes = {}
        for name in listing["시장"].unique():
            try:
                indexes[name] = load_price(INDEX[name])["Close"]
            except Exception:
                st.warning(f"{name} 지수를 받지 못해 상대강도(RS)는 제외됩니다.")
        bar, hits, failed = st.progress(0.0, "검색 중..."), [], 0
        with ThreadPoolExecutor(max_workers=8) as pool:
            jobs = pool.map(lambda r: scan_one(r, params, indexes), listing.itertuples())
            for i, (hit, err) in enumerate(jobs, 1):
                failed += err
                if hit:
                    hits.append(hit)
                bar.progress(i / len(listing), f"검색 중... {i}/{len(listing)}")
        bar.empty()
        st.session_state.result = (hits, failed, len(listing))

    if "result" not in st.session_state:
        st.info("왼쪽에서 조건을 정하고 '검색 시작'을 누르세요.")
        return
    hits, failed, total = st.session_state.result
    if failed:
        st.warning(f"{total}개 중 {failed}개 종목은 데이터를 받지 못했습니다.")
    if not hits:
        st.write("조건에 맞는 종목이 없습니다. 밴드폭 %를 올리거나 RSI 일수를 줄여 보세요.")
        return
    table = pd.DataFrame(hits)
    if "점수" in table:
        table = table.sort_values(["점수", "RS 60일(%)"], ascending=False).head(20)
    else:
        table = table.sort_values("거래량 배수", ascending=False)
    st.subheader(f"검색 결과 {len(table)}종목")
    st.dataframe(table, hide_index=True)
    st.download_button("CSV 저장", table.to_csv(index=False).encode("utf-8-sig"), "result.csv")
    names = dict(zip(table["코드"], table["종목명"]))
    code = st.selectbox("차트 보기", list(names), format_func=lambda c: f"{names[c]} ({c})")
    draw(code)


if __name__ == "__main__":
    main()
