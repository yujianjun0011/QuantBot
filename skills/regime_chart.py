"""
Bear Regime Dashboard: Generate an interactive HTML dashboard comparing
current bear episode against all historical episodes.

Episode definition:
  - START: Close crosses below 200MA
  - END:   Close > 200MA AND close > entry price
Trough = lowest closing price in the episode.

Outputs: output/bear_regime_dashboard.html
"""
import os
import sqlite3
import pandas as pd
import numpy as np
from plotly.subplots import make_subplots
import plotly.graph_objects as go


# ---------------------------------------------------------------------------
# Color palette
# ---------------------------------------------------------------------------
COLOR_PRICE = "#2962FF"
COLOR_MA200 = "#FF6D00"
COLOR_BEAR_ZONE = "rgba(255,0,0,0.10)"
COLOR_BEAR_ZONE_CURRENT = "rgba(255,0,0,0.25)"
COLOR_CURRENT = "#E91E63"
COLOR_HIST_LINES = [
    "#7986CB", "#4DB6AC", "#FFD54F", "#FF8A65", "#A1887F",
    "#90A4AE", "#CE93D8", "#80CBC4", "#BCAAA4", "#B0BEC5",
    "#9FA8DA", "#80DEEA", "#C5E1A5", "#FFCC80", "#EF9A9A",
]
COLOR_BG = "#FAFAFA"
COLOR_GRID = "#E0E0E0"
COLOR_GREEN = "#43A047"
COLOR_RED = "#E53935"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_data(db_path, ticker="QQQ"):
    conn = sqlite3.connect(db_path)
    df = pd.read_sql(
        "SELECT date, open, high, low, close, volume FROM daily_prices "
        "WHERE ticker=? ORDER BY date", conn, params=(ticker,),
    )
    conn.close()
    df["date"] = pd.to_datetime(df["date"])
    df.set_index("date", inplace=True)
    return df


def compute_features(df):
    df = df.copy()
    df["ema200"] = df["close"].ewm(span=200, adjust=False).mean()
    df["deviation_pct"] = (df["close"] - df["ema200"]) / df["ema200"] * 100
    df["std5"] = df["close"].rolling(5).std()
    df["std5_ret"] = df["close"].pct_change().rolling(5).std() * 100
    df["high_52w"] = df["high"].rolling(252, min_periods=1).max()
    df["dip_from_52w"] = (df["close"] - df["high_52w"]) / df["high_52w"] * 100

    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss
    df["rsi14"] = 100 - (100 / (1 + rs))
    df["roc20"] = df["close"].pct_change(periods=20) * 100

    df["below_200ma"] = df["close"] < df["ema200"]
    return df


def identify_episodes(df):
    """Identify bear episodes.
    START: close crosses below 200MA
    END:   close > 200MA AND close > entry_price
    """
    closes = df["close"].values
    ema200 = df["ema200"].values
    n = len(df)
    episodes = []

    i = 0
    while i < n:
        if i > 0 and closes[i] < ema200[i] and closes[i - 1] >= ema200[i - 1]:
            start_idx = i
            entry_price = closes[i - 1]  # previous day's close (last "safe" close)

            j = i + 1
            while j < n:
                if closes[j] > ema200[j] and closes[j] > entry_price:
                    break
                j += 1

            if j < n:
                episodes.append({
                    "start_idx": start_idx, "end_idx": j,
                    "entry_price": entry_price, "is_open": False,
                })
                i = j + 1
            else:
                episodes.append({
                    "start_idx": start_idx, "end_idx": n - 1,
                    "entry_price": entry_price, "is_open": True,
                })
                break
        else:
            i += 1
    return episodes


def episode_metrics(df, ep_info):
    """Compute summary metrics for one episode. Trough = lowest close."""
    s = ep_info["start_idx"]
    e = ep_info["end_idx"]
    entry_price = ep_info["entry_price"]
    is_open = ep_info["is_open"]
    ep = df.iloc[s : e + 1]
    duration = len(ep)

    days_below = int(ep["below_200ma"].sum())
    days_above = duration - days_below

    # Trough = lowest close
    trough_idx = ep["close"].idxmin()
    trough_pos = ep.index.get_loc(trough_idx)
    if isinstance(trough_pos, slice):
        trough_pos = trough_pos.start
    trough_price = ep["close"].min()

    max_dev = ep["deviation_pct"].min()
    trough_dev = ep.loc[trough_idx, "deviation_pct"]
    dip_entry = ((trough_price - entry_price) / entry_price) * 100
    dip_52w = ep["dip_from_52w"].min()

    cummax = ep["close"].cummax()
    intra_dd = ((ep["close"] - cummax) / cummax * 100).min()

    std5 = ep["std5"].dropna()

    return {
        "start": ep.index[0].strftime("%Y-%m-%d"),
        "end": ep.index[-1].strftime("%Y-%m-%d"),
        "status": "OPEN" if is_open else "CLOSED",
        "entry_price": entry_price,
        "trough_price": trough_price,
        "exit_price": ep["close"].iloc[-1],
        "duration": duration,
        "days_below": days_below,
        "days_above": days_above,
        "max_dev": max_dev,
        "trough_dev": trough_dev,
        "dip_entry": dip_entry,
        "dip_52w": dip_52w,
        "intra_dd": intra_dd,
        "max_std5": std5.max() if len(std5) else np.nan,
        "min_std5": std5.min() if len(std5) else np.nan,
        "avg_std5": std5.mean() if len(std5) else np.nan,
        "rsi_at_trough": ep.loc[trough_idx, "rsi14"] if pd.notna(trough_idx) else np.nan,
        "roc_at_trough": ep.loc[trough_idx, "roc20"] if pd.notna(trough_idx) else np.nan,
        "days_to_trough": trough_pos,
        "days_trough_exit": duration - 1 - trough_pos,
    }


# ---------------------------------------------------------------------------
# Chart builders
# ---------------------------------------------------------------------------
def build_chart1_price(fig, df, episodes, row=1, col=1):
    """Chart 1: QQQ price + 200MA with shaded bear zones."""
    for ep in episodes:
        s, e = ep["start_idx"], ep["end_idx"]
        color = COLOR_BEAR_ZONE_CURRENT if ep["is_open"] else COLOR_BEAR_ZONE
        fig.add_vrect(
            x0=df.index[s], x1=df.index[e],
            fillcolor=color, layer="below", line_width=0,
            row=row, col=col,
        )
        fig.add_shape(
            type="line",
            x0=df.index[s], x1=df.index[e],
            y0=ep["entry_price"], y1=ep["entry_price"],
            line=dict(color="#999", width=1, dash="dot"),
            row=row, col=col,
        )

    fig.add_trace(
        go.Scatter(
            x=df.index, y=df["close"], name="QQQ Close",
            line=dict(color=COLOR_PRICE, width=1.5),
            hovertemplate="%{x|%Y-%m-%d}<br>Close: %{y:.2f}<extra></extra>",
        ),
        row=row, col=col,
    )
    fig.add_trace(
        go.Scatter(
            x=df.index, y=df["ema200"], name="200 EMA",
            line=dict(color=COLOR_MA200, width=1.5, dash="dash"),
            hovertemplate="%{x|%Y-%m-%d}<br>200MA: %{y:.2f}<extra></extra>",
        ),
        row=row, col=col,
    )


def build_chart2_overlay(fig, df, episodes, row=2, col=1):
    """Chart 2: Episode overlay -- deviation% aligned to Day 0."""
    for idx, ep in enumerate(episodes):
        s, e = ep["start_idx"], ep["end_idx"]
        ep_data = df.iloc[s : e + 1]
        days = list(range(len(ep_data)))
        dev = ep_data["deviation_pct"].values
        label = ep_data.index[0].strftime("%Y-%m")

        if ep["is_open"]:
            fig.add_trace(
                go.Scatter(
                    x=days, y=dev, name=f"CURRENT ({label})",
                    line=dict(color=COLOR_CURRENT, width=3.5),
                    hovertemplate=f"Day %{{x}}<br>Deviation: %{{y:.2f}}%<extra>CURRENT</extra>",
                ),
                row=row, col=col,
            )
        else:
            color = COLOR_HIST_LINES[idx % len(COLOR_HIST_LINES)]
            fig.add_trace(
                go.Scatter(
                    x=days, y=dev, name=label,
                    line=dict(color=color, width=1.5),
                    opacity=0.6,
                    hovertemplate=f"Day %{{x}}<br>Deviation: %{{y:.2f}}%<extra>{label}</extra>",
                ),
                row=row, col=col,
            )

    fig.add_hline(y=0, line_dash="dot", line_color="#999", line_width=1, row=row, col=col)


def build_chart3_comparison(fig, df, episodes, row=3, col=1):
    """Chart 3: Current episode metrics vs historical ranges."""
    open_eps = [ep for ep in episodes if ep["is_open"]]
    closed_eps = [ep for ep in episodes if not ep["is_open"]]

    if not open_eps or len(closed_eps) < 1:
        fig.add_annotation(
            text="QQQ has no active bear episode -- all episodes are closed",
            xref="x3", yref="y3", x=0.5, y=0.5,
            showarrow=False, font=dict(size=16, color=COLOR_GREEN),
            row=row, col=col,
        )
        return

    all_metrics = [episode_metrics(df, ep) for ep in episodes]
    current = [m for m in all_metrics if m["status"] == "OPEN"][-1]
    historical = [m for m in all_metrics if m["status"] == "CLOSED"]

    metrics_to_compare = [
        ("duration", "Duration (days)", False),
        ("max_dev", "Max Deviation %", True),
        ("trough_dev", "Trough Deviation %", True),
        ("dip_entry", "Max Dip from Entry %", True),
        ("dip_52w", "Dip from 52w High %", True),
        ("intra_dd", "Intra Drawdown %", True),
        ("max_std5", "Max Volatility (Std5)", False),
        ("rsi_at_trough", "RSI(14) at Trough", False),
    ]

    categories = []
    current_vals = []
    hist_mins = []
    hist_medians = []
    hist_maxs = []
    percentiles = []

    for key, label, more_negative_is_worse in metrics_to_compare:
        cur_val = current[key]
        hist_vals = [m[key] for m in historical if pd.notna(m[key])]
        if not hist_vals or pd.isna(cur_val):
            continue

        categories.append(label)
        current_vals.append(cur_val)
        hist_mins.append(min(hist_vals))
        hist_medians.append(float(np.median(hist_vals)))
        hist_maxs.append(max(hist_vals))

        if more_negative_is_worse:
            pct = sum(1 for v in hist_vals if v >= cur_val) / len(hist_vals) * 100
        else:
            pct = sum(1 for v in hist_vals if v <= cur_val) / len(hist_vals) * 100
        percentiles.append(pct)

    fig.add_trace(
        go.Bar(
            y=categories, x=hist_medians, name="Historical Median",
            orientation="h", marker_color="#B0BEC5", opacity=0.6,
            hovertemplate="%{y}: median %{x:.1f}<extra></extra>",
        ),
        row=row, col=col,
    )
    fig.add_trace(
        go.Scatter(
            y=categories, x=current_vals, name="Current Episode",
            mode="markers+text",
            marker=dict(color=COLOR_CURRENT, size=14, symbol="diamond"),
            text=[f"{p:.0f}th pct" for p in percentiles],
            textposition="middle right",
            textfont=dict(size=11, color=COLOR_CURRENT),
            hovertemplate="%{y}: %{x:.2f}<extra>Current</extra>",
        ),
        row=row, col=col,
    )

    for i, cat in enumerate(categories):
        fig.add_shape(
            type="line",
            y0=cat, y1=cat, x0=hist_mins[i], x1=hist_maxs[i],
            line=dict(color="#78909C", width=2),
            row=row, col=col,
        )


def build_chart4_table(fig, df, episodes, row=4, col=1):
    """Chart 4: Episode summary table."""
    all_metrics = [episode_metrics(df, ep) for ep in episodes]

    headers = [
        "Period", "Status", "Entry$", "Trough$", "Exit$",
        "Days", "Below/Above",
        "Max Dev%", "Trough Dev%", "Dip Entry%", "Dip 52wH%",
        "Intra DD%", "Max Std5", "RSI@Trough", "ROC@Trough",
        "Days to Trough",
    ]

    cells = {h: [] for h in headers}
    fill_colors = []

    for m in all_metrics:
        is_open = m["status"] == "OPEN"
        cells["Period"].append(f"{m['start']} to {m['end']}")
        cells["Status"].append(m["status"])
        cells["Entry$"].append(f"{m['entry_price']:.2f}")
        cells["Trough$"].append(f"{m['trough_price']:.2f}")
        cells["Exit$"].append(f"{m['exit_price']:.2f}")
        cells["Days"].append(m["duration"])
        cells["Below/Above"].append(f"{m['days_below']}/{m['days_above']}")
        cells["Max Dev%"].append(f"{m['max_dev']:.1f}")
        cells["Trough Dev%"].append(f"{m['trough_dev']:.1f}")
        cells["Dip Entry%"].append(f"{m['dip_entry']:.1f}")
        cells["Dip 52wH%"].append(f"{m['dip_52w']:.1f}")
        cells["Intra DD%"].append(f"{m['intra_dd']:.1f}")
        cells["Max Std5"].append(f"{m['max_std5']:.1f}" if pd.notna(m["max_std5"]) else "-")
        cells["RSI@Trough"].append(f"{m['rsi_at_trough']:.1f}" if pd.notna(m["rsi_at_trough"]) else "-")
        cells["ROC@Trough"].append(f"{m['roc_at_trough']:.1f}" if pd.notna(m["roc_at_trough"]) else "-")
        cells["Days to Trough"].append(m["days_to_trough"])
        fill_colors.append(COLOR_BEAR_ZONE_CURRENT if is_open else "white")

    fig.add_trace(
        go.Table(
            header=dict(
                values=[f"<b>{h}</b>" for h in headers],
                fill_color="#37474F", font=dict(color="white", size=11),
                align="center", height=30,
            ),
            cells=dict(
                values=[cells[h] for h in headers],
                fill_color=[fill_colors] * len(headers),
                font=dict(size=11),
                align="center", height=26,
            ),
        ),
        row=row, col=col,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def generate_dashboard(db_path, ticker="QQQ", min_duration=5):
    print(f"Loading {ticker} data...")
    df = load_data(db_path, ticker)
    print(f"  {len(df)} days ({df.index[0].date()} to {df.index[-1].date()})")

    df = compute_features(df)
    all_episodes = identify_episodes(df)

    episodes = [ep for ep in all_episodes if (ep["end_idx"] - ep["start_idx"] + 1) >= min_duration]
    print(f"  {len(episodes)} episodes (>={min_duration} days)")

    has_open = any(ep["is_open"] for ep in episodes)
    latest = df.iloc[-1]
    last_date = df.index[-1].strftime("%Y-%m-%d")

    if has_open:
        open_ep = [ep for ep in episodes if ep["is_open"]][-1]
        days_in = open_ep["end_idx"] - open_ep["start_idx"] + 1
        entry_p = open_ep["entry_price"]
        exit_target = max(entry_p, latest["ema200"])
        status_text = (
            f"BEAR EPISODE ACTIVE | Day {days_in} | "
            f"Entry: {entry_p:.2f} | Close: {latest['close']:.2f} | "
            f"200MA: {latest['ema200']:.2f} | "
            f"Dev: {latest['deviation_pct']:+.2f}% | "
            f"Exit needs close > {exit_target:.2f}"
        )
        status_color = COLOR_RED
    else:
        status_text = (
            f"NO ACTIVE EPISODE | Close: {latest['close']:.2f} | "
            f"200MA: {latest['ema200']:.2f} | "
            f"Dev: {latest['deviation_pct']:+.2f}%"
        )
        status_color = COLOR_GREEN

    fig = make_subplots(
        rows=4, cols=1,
        row_heights=[0.30, 0.30, 0.20, 0.20],
        subplot_titles=[
            f"QQQ Price & 200 EMA (as of {last_date})",
            "Episode Overlay: Deviation from 200MA (Day 0 = episode start)",
            "Current Episode vs Historical Range",
            "All Bear Episodes (Trough = lowest close)",
        ],
        specs=[
            [{"type": "xy"}],
            [{"type": "xy"}],
            [{"type": "xy"}],
            [{"type": "table"}],
        ],
        vertical_spacing=0.07,
    )

    build_chart1_price(fig, df, episodes, row=1, col=1)
    build_chart2_overlay(fig, df, episodes, row=2, col=1)
    build_chart3_comparison(fig, df, episodes, row=3, col=1)
    build_chart4_table(fig, df, episodes, row=4, col=1)

    fig.update_layout(
        height=1600,
        width=1400,
        title=dict(
            text=(
                f"<b>QQQ Bear Regime Monitor</b><br>"
                f"<span style='font-size:14px;color:{status_color}'>{status_text}</span>"
            ),
            x=0.5, font=dict(size=20),
        ),
        showlegend=True,
        legend=dict(
            orientation="h", yanchor="bottom", y=-0.02,
            xanchor="center", x=0.5, font=dict(size=10),
        ),
        plot_bgcolor=COLOR_BG,
        paper_bgcolor="white",
        font=dict(family="Arial, sans-serif"),
    )

    fig.update_xaxes(gridcolor=COLOR_GRID, row=1, col=1)
    fig.update_yaxes(gridcolor=COLOR_GRID, title_text="Price ($)", row=1, col=1)
    fig.update_xaxes(gridcolor=COLOR_GRID, title_text="Trading Days Since Episode Start", row=2, col=1)
    fig.update_yaxes(gridcolor=COLOR_GRID, title_text="Deviation from 200MA (%)", row=2, col=1)
    fig.update_xaxes(gridcolor=COLOR_GRID, row=3, col=1)

    output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "bear_regime_dashboard.html")
    fig.write_html(output_path, include_plotlyjs=True)
    print(f"\nDashboard saved to: {output_path}")
    return output_path


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    db_path = os.path.join(base_dir, "data", "market_data.db")
    generate_dashboard(db_path, ticker="QQQ", min_duration=5)
