import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri"]
UP, DOWN = "#12805c", "#c2412d"
RANGES = {"YTD": None, "1 month": 1, "3 months": 3, "6 months": 6,
          "1 year": 12, "2 years": 24, "5 years": 60}

st.set_page_config(page_title="Next-week forecast", layout="wide")


# ---------- data ----------
@st.cache_data(ttl=3600, show_spinner="Downloading prices...")
def load(ticker):
    df = yf.download(ticker, period="max", auto_adjust=True,
                     multi_level_index=False, progress=False)
    if df.empty:
        raise ValueError("No data returned")  # errors are not cached
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    now = pd.Timestamp.now(tz="America/New_York")
    if df.index[-1].date() == now.date() and now.hour < 17:
        df = df.iloc[:-1]  # today's candle is not final yet
    return df


def build_weeks(df, definition):
    base = df["Open"] if definition == "Close vs open" else df["Close"].shift()
    green = (df["Close"] >= base).astype(int)
    rows = []
    for _, g in df.groupby(pd.Grouper(freq="W-SUN")):
        if list(g.index.weekday) != [0, 1, 2, 3, 4]:
            continue  # holiday or unfinished week
        c = green.loc[g.index].to_numpy()
        ret = (g["Close"].iloc[-1] / g["Open"].iloc[0] - 1) * 100
        rows.append({"Start": g.index[0], **dict(zip(DAYS, c)),
                     "Pattern": "-".join("G" if x else "R" for x in c),
                     "Return %": ret, "Up": int(ret >= 0)})
    return pd.DataFrame(rows)


# ---------- ACO-style forecast ----------
def predict(hist, col, lookback, alpha, beta, min_count):
    p_same = hist[col].tail(lookback).mean()
    pats, starts = hist["Pattern"].to_numpy(), hist["Start"]
    follows = starts.diff().dt.days.to_numpy() == 7  # truly the next week
    idx = [j + 1 for j in range(len(hist) - 1)
           if pats[j] == pats[-1] and follows[j + 1]]
    p_pat = hist[col].iloc[idx].mean() if len(idx) >= min_count else hist[col].mean()
    s, p = np.clip([p_same, p_pat], 1e-6, 1 - 1e-6)
    g = s**alpha * p**beta
    r = (1 - s)**alpha * (1 - p)**beta
    final = g / (g + r) if g + r > 0 else 0.5
    return p_same, p_pat, final, len(idx)


@st.cache_data(show_spinner=False)
def backtest(weeks, window, params):
    """Predict each past week using only the weeks before it."""
    out = []
    for t in range(max(window, len(weeks) - 104), len(weeks)):
        p = predict(weeks.iloc[t - window:t], "Up", *params)[2]
        out.append((int(p >= 0.5), weeks["Up"].iloc[t]))
    return out


# ---------- sidebar ----------
with st.sidebar:
    st.header("Settings")
    ticker = st.text_input("Ticker", "SOXL").strip().upper()
    span = st.selectbox("History used", list(RANGES), index=4)
    definition = st.radio("A green day means", ["Close vs open", "Close vs previous close"])
    st.subheader("ACO parameters")
    alpha = st.slider("Alpha: weight on recent same-day history", 0.0, 5.0, 1.0, 0.1)
    beta = st.slider("Beta: weight on 5-day pattern history", 0.0, 5.0, 1.0, 0.1)
    lookback = st.slider("Recent weeks for same-day history", 2, 52, 12)
    min_count = st.slider("Minimum pattern matches", 1, 10, 3)
    if st.button("Refresh prices now"):
        st.cache_data.clear()


@st.fragment(run_every="1h")  # an open page updates itself
def dashboard():
    try:
        df = load(ticker)
    except Exception as e:
        st.error(f"Could not load {ticker}. Check the symbol or try again later. ({e})")
        return
    last = df.index[-1]
    months = RANGES[span]
    start = pd.Timestamp(last.year, 1, 1) if months is None else last - pd.DateOffset(months=months)
    days = df[df.index >= start]
    weeks = build_weeks(df, definition)
    hist = weeks[weeks["Start"] >= start].reset_index(drop=True) if len(weeks) else weeks
    if len(hist) < 2:
        st.warning("Fewer than 2 complete weeks in this range. Choose a longer one.")
        return

    params = (lookback, alpha, beta, min_count)
    target = last + pd.Timedelta(days=7 - last.weekday())
    _, _, p_up, matches = predict(hist, "Up", *params)
    word, color = ("Rise", UP) if p_up >= 0.5 else ("Fall", DOWN)

    st.title(f"{ticker}, week of {target:%d %b %Y}")
    st.markdown(f"<div style='font-size:5rem;font-weight:800;color:{color};line-height:1'>{word}</div>",
                unsafe_allow_html=True)
    st.write(f"Score for a rise: **{p_up:.0%}**. Prices up to {last:%d %b %Y}. "
             f"Based on {len(hist)} full weeks; last pattern {hist['Pattern'].iloc[-1]} "
             f"(week of {hist['Start'].iloc[-1]:%d %b}), {matches} matches.")
    if len(hist) < 26 or matches < min_count:
        st.warning("Small sample: treat this as very weak. "
                   "With too few matches, the overall average replaces the pattern score.")

    test = backtest(weeks, len(hist), params)
    if test:
        hit = np.mean([p == a for p, a in test])
        base = np.mean([a for _, a in test])
        a, b = st.columns(2)
        a.metric(f"Model accuracy, last {len(test)} weeks", f"{hit:.0%}")
        b.metric("Always guessing 'rise'", f"{base:.0%}")
        if hit <= base + 0.05:
            st.info("The model has not clearly beaten simply guessing 'rise' with these settings.")

    t1, t2, t3, t4 = st.tabs(["Daily forecast", "Patterns", "Timeline", "Volatility"])
    with t1:
        rows = []
        for d in DAYS:
            s, p, f, _ = predict(hist, d, *params)
            rows.append({"Day": d, "Same-day %": s * 100, "Pattern %": p * 100,
                         "Combined %": f * 100, "Call": "Green" if f >= 0.5 else "Red"})
        f = pd.DataFrame(rows)
        fig = px.bar(f, x="Day", y=["Same-day %", "Pattern %", "Combined %"], barmode="group",
                     labels={"value": "Chance of green (%)", "variable": ""})
        fig.add_hline(y=50, line_dash="dash")
        st.plotly_chart(fig)
        st.dataframe(f.round(1), hide_index=True)
    with t2:
        s = hist.groupby("Pattern")["Return %"].agg(Count="count", Average="mean")
        s = s.sort_values("Count", ascending=False).head(15).reset_index()
        st.plotly_chart(px.bar(s, x="Pattern", y="Count", hover_data=["Average"]))
        n = hist[DAYS].sum(axis=1).value_counts().reindex(range(6), fill_value=0)
        st.plotly_chart(px.bar(x=n.index, y=n.values,
                               labels={"x": "Green days in the week", "y": "Weeks"}))
    with t3:
        h = hist.iloc[::-1]
        grid = go.Heatmap(z=h[DAYS].to_numpy(), x=DAYS, y=h["Start"].dt.strftime("%Y-%m-%d"),
                          zmin=0, zmax=1, colorscale=[[0, DOWN], [1, UP]],
                          showscale=False, xgap=2, ygap=1)
        fig = go.Figure(grid)
        fig.update_layout(height=max(350, 18 * len(h)))
        fig.update_yaxes(autorange="reversed", type="category")
        st.plotly_chart(fig)
        st.dataframe(h[["Start", "Pattern", "Return %"]].round(2), hide_index=True)
    with t4:
        v = days.assign(Range=(days["High"] / days["Low"] - 1) * 100,
                        Day=np.select([days["Close"] > days["Open"], days["Close"] < days["Open"]],
                                      ["Green", "Red"], "Flat"))
        st.write(f"High-low range: median **{v['Range'].median():.2f}%**, "
                 f"mean **{v['Range'].mean():.2f}%**, largest **{v['Range'].max():.2f}%**.")
        colors = {"Green": UP, "Red": DOWN, "Flat": "gray"}
        st.plotly_chart(px.bar(v, x=v.index, y="Range", color="Day", color_discrete_map=colors))
        st.plotly_chart(px.histogram(v, x="Range", color="Day", barmode="overlay",
                                     color_discrete_map=colors))
        st.dataframe(v.groupby("Day")["Range"].describe().round(2))

    st.caption("A study tool based on past price patterns, not financial advice.")


dashboard()
