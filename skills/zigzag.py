"""
Weekly ZigZag pivot labelling.

A pivot high is confirmed once price falls `threshold` below the running high
(and vice versa for lows). `confirm_date` is the first week the pivot became
knowable — anything using these labels as targets must only use features
available at or before the pivot date, and live signals can only act after
`confirm_date`.

Run:
    py -m skills.zigzag [TICKER ...]  -> output/<ticker>_weekly_zigzag.html
"""
import os
import sqlite3
import sys

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# QUANTBOT_DB lets the cloud job use a fresh, slim database without touching this checkout.
DB_PATH = os.environ.get("QUANTBOT_DB") or os.path.join(BASE_DIR, "data", "market_data.db")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

THRESHOLDS = [0.08, 0.10, 0.15]
DEFAULT_THRESHOLD = 0.10


def load_weekly(ticker, db_path=DB_PATH):
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql(
            "SELECT date, open, high, low, close, volume FROM daily_prices "
            "WHERE ticker = ? ORDER BY date",
            conn, params=(ticker,), parse_dates=["date"],
        )
    if df.empty:
        raise ValueError(f"No price data for {ticker}")
    df = df.set_index("date")
    weekly = df.resample("W-FRI").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    ).dropna(subset=["close"])
    return weekly


def zigzag(weekly, threshold=DEFAULT_THRESHOLD):
    """Return a DataFrame of pivots: date, type, price, confirm_date, confirmed."""
    highs, lows, dates = weekly["high"].values, weekly["low"].values, weekly.index
    n = len(weekly)
    pivots = []
    trend = 0
    hi_i = lo_i = ext = 0

    for i in range(1, n):
        if trend == 0:
            if highs[i] > highs[hi_i]:
                hi_i = i
            if lows[i] < lows[lo_i]:
                lo_i = i
            if highs[hi_i] / lows[lo_i] - 1 >= threshold:
                if lo_i < hi_i:
                    pivots.append((lo_i, "low", lows[lo_i], i))
                    trend, ext = 1, hi_i
                else:
                    pivots.append((hi_i, "high", highs[hi_i], i))
                    trend, ext = -1, lo_i
        elif trend == 1:
            if highs[i] >= highs[ext]:
                ext = i
            elif lows[i] <= highs[ext] * (1 - threshold):
                pivots.append((ext, "high", highs[ext], i))
                trend, ext = -1, i
        else:
            if lows[i] <= lows[ext]:
                ext = i
            elif highs[i] >= lows[ext] * (1 + threshold):
                pivots.append((ext, "low", lows[ext], i))
                trend, ext = 1, i

    rows = [
        {"date": dates[p], "type": t, "price": price,
         "confirm_date": dates[c], "confirmed": True}
        for p, t, price, c in pivots
    ]
    if trend != 0:
        rows.append({
            "date": dates[ext],
            "type": "high" if trend == 1 else "low",
            "price": highs[ext] if trend == 1 else lows[ext],
            "confirm_date": pd.NaT,
            "confirmed": False,
        })

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["swing_pct"] = out["price"].pct_change() * 100
    idx = weekly.index
    pos = idx.get_indexer(out["date"])
    out["weeks"] = pd.Series(pos).diff().values
    cpos = idx.get_indexer(out["confirm_date"])
    out["confirm_lag_wk"] = [c - p if c >= 0 else None for p, c in zip(pos, cpos)]
    return out


def build_chart(ticker, weekly, results, default=DEFAULT_THRESHOLD):
    fig = make_subplots(
        rows=2, cols=1, row_heights=[0.68, 0.32], vertical_spacing=0.06,
        specs=[[{"type": "xy"}], [{"type": "table"}]],
    )

    ma40 = weekly["close"].rolling(40).mean()
    fig.add_trace(go.Candlestick(
        x=weekly.index, open=weekly["open"], high=weekly["high"],
        low=weekly["low"], close=weekly["close"], name="Weekly",
        increasing_line_color="#26A69A", decreasing_line_color="#EF5350",
        increasing_line_width=1, decreasing_line_width=1,
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=weekly.index, y=ma40, name="40W MA",
        line=dict(color="#FF9800", width=1.4),
    ), row=1, col=1)
    n_static = 2

    per_threshold = 5
    for th in THRESHOLDS:
        piv = results[th]
        visible = th == default
        conf = piv[piv["confirmed"]]
        tent = piv[~piv["confirmed"]]
        highs, lows = conf[conf["type"] == "high"], conf[conf["type"] == "low"]

        fig.add_trace(go.Scatter(
            x=piv["date"], y=piv["price"], mode="lines",
            line=dict(color="#3F51B5", width=1.6), name=f"ZigZag {th:.0%}",
            visible=visible, hoverinfo="skip",
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=highs["date"], y=highs["price"] * 1.02, mode="markers+text",
            marker=dict(symbol="triangle-down", size=11, color="#D32F2F"),
            text=["" if pd.isna(s) else f"{s:+.0f}%" for s in highs["swing_pct"]],
            textposition="top center", textfont=dict(size=9, color="#D32F2F"),
            name="Pivot high", visible=visible,
            customdata=highs[["price", "confirm_date", "confirm_lag_wk"]].astype(str),
            hovertemplate="<b>High</b> %{x|%Y-%m-%d}<br>Price %{customdata[0]}"
                          "<br>Confirmed %{customdata[1]} (+%{customdata[2]}w)<extra></extra>",
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=lows["date"], y=lows["price"] * 0.98, mode="markers+text",
            marker=dict(symbol="triangle-up", size=11, color="#2E7D32"),
            text=["" if pd.isna(s) else f"{s:+.0f}%" for s in lows["swing_pct"]],
            textposition="bottom center", textfont=dict(size=9, color="#2E7D32"),
            name="Pivot low", visible=visible,
            customdata=lows[["price", "confirm_date", "confirm_lag_wk"]].astype(str),
            hovertemplate="<b>Low</b> %{x|%Y-%m-%d}<br>Price %{customdata[0]}"
                          "<br>Confirmed %{customdata[1]} (+%{customdata[2]}w)<extra></extra>",
        ), row=1, col=1)
        conf_y = weekly.loc[conf["confirm_date"], "close"].values
        fig.add_trace(go.Scatter(
            x=conf["confirm_date"], y=conf_y, mode="markers",
            marker=dict(symbol="x-thin", size=8, line=dict(width=2, color="#616161")),
            name="Confirmation week", visible=visible,
            hovertemplate="Confirmed %{x|%Y-%m-%d}<extra></extra>",
        ), row=1, col=1)

        table = piv.copy()
        table["date"] = table["date"].dt.strftime("%Y-%m-%d")
        table["confirm_date"] = table["confirm_date"].dt.strftime("%Y-%m-%d").fillna("pending")
        fill = [["#FFEBEE" if t == "high" else "#E8F5E9" for t in table["type"]]]
        fig.add_trace(go.Table(
            header=dict(values=["Pivot date", "Type", "Price", "Swing %", "Weeks",
                                "Confirmed", "Lag (wk)"],
                        fill_color="#37474F", font=dict(color="white", size=11)),
            cells=dict(values=[
                table["date"], table["type"], table["price"].round(2),
                table["swing_pct"].round(1).astype(object).where(table["swing_pct"].notna(), ""),
                table["weeks"].astype(object).where(table["weeks"].notna(), ""),
                table["confirm_date"],
                table["confirm_lag_wk"].astype(object).where(table["confirm_lag_wk"].notna(), ""),
            ], fill_color=fill * 7, font=dict(size=10), height=22),
            visible=visible,
        ), row=2, col=1)

    n_th = len(THRESHOLDS)
    group = per_threshold
    buttons = []
    for k, th in enumerate(THRESHOLDS):
        vis = [True] * n_static
        for j in range(n_th):
            vis += [j == k] * group
        piv = results[th]
        nh = int(((piv["type"] == "high") & piv["confirmed"]).sum())
        nl = int(((piv["type"] == "low") & piv["confirmed"]).sum())
        buttons.append(dict(
            label=f"{th:.0%}", method="update",
            args=[{"visible": vis},
                  {"title.text": f"{ticker} weekly ZigZag — threshold {th:.0%} "
                                 f"({nh} highs, {nl} lows confirmed)"}],
        ))

    piv = results[default]
    nh = int(((piv["type"] == "high") & piv["confirmed"]).sum())
    nl = int(((piv["type"] == "low") & piv["confirmed"]).sum())
    fig.update_layout(
        title=dict(text=f"{ticker} weekly ZigZag — threshold {default:.0%} "
                        f"({nh} highs, {nl} lows confirmed)",
                   x=0.01, y=0.995, yanchor="top", font=dict(size=15)),
        updatemenus=[dict(
            type="buttons", direction="right", x=0.0, xanchor="left",
            y=1.065, yanchor="bottom",
            buttons=buttons, active=THRESHOLDS.index(default),
        )],
        template="plotly_white", height=1100, hovermode="closest",
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", x=0.0, y=1.0, yanchor="bottom", font=dict(size=10)),
        margin=dict(l=55, r=20, t=150, b=30),
    )
    fig.update_yaxes(title_text="Price (SGD, unadjusted, log)", type="log", row=1, col=1)
    return fig


def main(ticker="D05.SI"):
    weekly = load_weekly(ticker)
    results = {th: zigzag(weekly, th) for th in THRESHOLDS}

    for th, piv in results.items():
        conf = piv[piv["confirmed"]]
        print(f"\n=== {ticker} threshold {th:.0%}: {len(conf)} confirmed pivots "
              f"({(conf['type'] == 'high').sum()} highs / {(conf['type'] == 'low').sum()} lows), "
              f"median swing {conf['swing_pct'].abs().median():.1f}%, "
              f"median confirm lag {pd.Series(conf['confirm_lag_wk']).median():.0f}w")
    print(f"\nPivots at {DEFAULT_THRESHOLD:.0%}:")
    print(results[DEFAULT_THRESHOLD].to_string(index=False))

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out = os.path.join(OUTPUT_DIR, f"{ticker.replace('.', '_').lower()}_weekly_zigzag.html")
    build_chart(ticker, weekly, results).write_html(out, include_plotlyjs="cdn")
    print(f"\nChart: {out}")


if __name__ == "__main__":
    for t in sys.argv[1:] or ["D05.SI"]:
        main(t)
