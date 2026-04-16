"""
Bear Regime Infographic: Generate a polished, print-ready HTML infographic
summarizing all historical QQQ bear episodes.

Supports lang="en" (English) and lang="zh" (Chinese).
Outputs: output/bear_regime_infographic_{lang}.html
"""
import os
import sqlite3
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.io as pio


# ---------------------------------------------------------------------------
# Translations
# ---------------------------------------------------------------------------
TRANSLATIONS = {
    "en": {
        "page_title": "QQQ Bear Regime Infographic",
        "header_title": 'QQQ <span>Bear Regime</span> Playbook',
        "header_subtitle": "{n_eps} episodes analyzed across {date_range} &mdash; {n_days} trading days",
        "date_badge": "Data as of {last_date}",
        "def_title": "Episode Definition:",
        "def_body": (
            'Start when QQQ close crosses below 200-day EMA. Entry price = previous day\'s close. '
            'End when close recovers above <em>both</em> the 200 EMA and the entry price. '
            '<strong>Trough</strong> = lowest closing price during the episode. '
            'All "at worst" indicators reference the trough.'
        ),
        "days": "days",
        # Stat card labels (7 indicators)
        "card_duration": "Episode Duration",
        "card_days_to_trough": "Days to Trough",
        "card_days_to_exit": "Trough to Exit",
        "card_dip_entry": "Dip from Entry",
        "card_dip_52w": "Dip from 52w High",
        "card_max_dev": "Max Dev from 200MA",
        "card_std5_ret": "Trough Volatility",
        "card_std5_ret_sub": "Median of max in episodes",
        "card_median": "Median",
        "card_min": "Min",
        "card_max": "Max",
        "card_unit_days": "days",
        "card_unit_pct": "%",
        "card_total_episodes": "Total Episodes Analyzed",
        "sec_timeline": "Episode Timeline",
        "sec_timeline_desc": "Duration of each episode. Color intensity reflects severity of dip from entry price.",
        "sec_scatter": "Duration vs Severity",
        "sec_scatter_desc": "Bubble size = peak volatility (Std5). Color = max deviation from 200MA.",
        "sec_box": "Metric Distributions",
        "sec_box_desc": "Distribution of key metrics across all episodes. Diamond = mean.",
        "sec_overlay": "Episode Overlay",
        "sec_overlay_desc": "All episodes aligned to Day 0, showing deviation from 200MA trajectory.",
        "sec_heatmap": "Episode Comparison Heatmap",
        "sec_heatmap_desc": "Metrics normalized 0-1 per column. Actual values shown in cells. Red = more extreme.",
        "sec_table": "Full Episode Detail",
        "footer": (
            "<strong>QuantBot Bear Regime Analysis</strong> &mdash; "
            "Generated from {n_days} trading days of {ticker} data &mdash; "
            "Trough = lowest close in episode &mdash; "
            "Entry price = previous day's close before 200MA breakdown"
        ),
        # Chart labels
        "chart_duration_days": "Duration (trading days)",
        "chart_dip_entry": "Max Dip from Entry (%)",
        "chart_dev_200ma": "Deviation from 200MA (%)",
        "chart_days_since": "Trading Days Since Episode Start",
        "chart_max_dev": "Max Dev%",
        # Box plot labels
        "box_duration": "Duration (days)",
        "box_max_dev": "Max Deviation %",
        "box_dip_entry": "Dip from Entry %",
        "box_dip_52w": "Dip from 52w High %",
        "box_rsi": "RSI at Trough",
        "box_vol": "Max Volatility",
        # Heatmap labels
        "hm_duration": "Duration",
        "hm_max_dev": "Max Dev%",
        "hm_trough_dev": "Trough Dev%",
        "hm_dip_entry": "Dip Entry%",
        "hm_dip_52w": "Dip 52wH%",
        "hm_intra_dd": "Intra DD%",
        "hm_max_vol": "Max Vol",
        "hm_rsi": "RSI@Tr",
        "hm_days_tr": "Days to Tr",
        "hm_days_exit": "Days Tr->Exit",
        # Table headers
        "th_num": "#",
        "th_period": "Period",
        "th_days": "Days",
        "th_below_above": "Below/Above",
        "th_dip_entry": "Dip Entry%",
        "th_max_dev": "Max Dev%",
        "th_trough_dev": "Trough Dev%",
        "th_dip_52w": "Dip 52wH%",
        "th_max_std5": "Max Std5",
        "th_std5_ret": "Std Ret@Tr",
        "th_std5_ret_max": "Std Ret Max",
        "th_rsi": "RSI@Tr",
        "th_days_tr": "Days to Tr",
        "th_tr_exit": "Tr->Exit",
    },
    "zh": {
        "page_title": "QQQ 熊市区间信息图",
        "header_title": '美股（纳斯达克）<span>熊市生存</span>手册',
        "header_subtitle": "分析了 {date_range} 期间的 {n_eps} 个熊市区间 &mdash; 共 {n_days} 个交易日",
        "date_badge": "数据截至 {last_date}",
        "def_title": "熊市区间定义：",
        "def_body": (
            'QQQ收盘价跌破200日均线时开始。入场价 = 跌破前一日的收盘价。'
            '当收盘价同时回升至200日均线<em>和</em>入场价之上时结束。'
            '<strong>谷底</strong> = 区间内最低收盘价。'
            '所有"最差值"指标均以谷底为参考点。'
        ),
        "days": "天",
        # Stat card labels (7 indicators)
        "card_duration": "区间持续天数",
        "card_days_to_trough": "到达谷底天数",
        "card_days_to_exit": "谷底到结束天数",
        "card_dip_entry": "入场跌幅",
        "card_dip_52w": "52周高点跌幅",
        "card_max_dev": "200MA最大偏离",
        "card_std5_ret": "谷底波动率",
        "card_std5_ret_sub": "各区间最大值的中位数",
        "card_median": "中位数",
        "card_min": "最小值",
        "card_max": "最大值",
        "card_unit_days": "天",
        "card_unit_pct": "%",
        "card_total_episodes": "分析的熊市区间总数",
        "sec_timeline": "区间时间线",
        "sec_timeline_desc": "每个区间的持续时间。颜色深浅反映入场跌幅的严重程度。",
        "sec_scatter": "持续时间 vs 严重程度",
        "sec_scatter_desc": "气泡大小 = 峰值波动率(Std5)，颜色 = 200日均线最大偏离度。",
        "sec_box": "指标分布",
        "sec_box_desc": "所有区间关键指标的分布情况。菱形 = 均值。",
        "sec_overlay": "区间叠加对比",
        "sec_overlay_desc": "所有区间对齐至第0天，展示偏离200日均线的轨迹。",
        "sec_heatmap": "区间对比热力图",
        "sec_heatmap_desc": "各列按0-1标准化，格内为实际值。红色 = 更极端。",
        "sec_table": "完整区间明细",
        "footer": (
            "<strong>QuantBot 熊市区间分析</strong> &mdash; "
            "基于 {ticker} 的 {n_days} 个交易日数据生成 &mdash; "
            "谷底 = 区间内最低收盘价 &mdash; "
            "入场价 = 跌破200日均线前一日收盘价"
        ),
        # Chart labels
        "chart_duration_days": "持续天数（交易日）",
        "chart_dip_entry": "入场最大跌幅 (%)",
        "chart_dev_200ma": "偏离200日均线 (%)",
        "chart_days_since": "区间开始后的交易日",
        "chart_max_dev": "最大偏离%",
        # Box plot labels
        "box_duration": "持续天数",
        "box_max_dev": "最大偏离%",
        "box_dip_entry": "入场跌幅%",
        "box_dip_52w": "52周高点跌幅%",
        "box_rsi": "谷底RSI",
        "box_vol": "最大波动率",
        # Heatmap labels
        "hm_duration": "天数",
        "hm_max_dev": "最大偏离%",
        "hm_trough_dev": "谷底偏离%",
        "hm_dip_entry": "入场跌幅%",
        "hm_dip_52w": "52周跌幅%",
        "hm_intra_dd": "区间回撤%",
        "hm_max_vol": "最大波动",
        "hm_rsi": "RSI",
        "hm_days_tr": "到谷底天数",
        "hm_days_exit": "恢复天数",
        # Table headers
        "th_num": "#",
        "th_period": "区间",
        "th_days": "天数",
        "th_below_above": "低于/高于",
        "th_dip_entry": "入场跌幅%",
        "th_max_dev": "最大偏离%",
        "th_trough_dev": "谷底偏离%",
        "th_dip_52w": "52周跌幅%",
        "th_max_std5": "最大Std5",
        "th_std5_ret": "谷底Std%",
        "th_std5_ret_max": "最大Std%",
        "th_rsi": "谷底RSI",
        "th_days_tr": "到谷底",
        "th_tr_exit": "谷底到结束",
    },
}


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
    df["std5_ret"] = df["close"].pct_change().rolling(5).std() * 100  # 5-day std of returns (%)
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
    closes = df["close"].values
    ema200 = df["ema200"].values
    n = len(df)
    episodes = []
    i = 0
    while i < n:
        if i > 0 and closes[i] < ema200[i] and closes[i - 1] >= ema200[i - 1]:
            start_idx = i
            entry_price = closes[i - 1]
            j = i + 1
            while j < n:
                if closes[j] > ema200[j] and closes[j] > entry_price:
                    break
                j += 1
            if j < n:
                episodes.append({"start_idx": start_idx, "end_idx": j, "entry_price": entry_price, "is_open": False})
                i = j + 1
            else:
                episodes.append({"start_idx": start_idx, "end_idx": n - 1, "entry_price": entry_price, "is_open": True})
                break
        else:
            i += 1
    return episodes


def episode_metrics(df, ep):
    s, e = ep["start_idx"], ep["end_idx"]
    entry_price = ep["entry_price"]
    is_open = ep["is_open"]
    data = df.iloc[s : e + 1]
    duration = len(data)
    days_below = int(data["below_200ma"].sum())

    trough_idx = data["close"].idxmin()
    trough_pos = data.index.get_loc(trough_idx)
    if isinstance(trough_pos, slice):
        trough_pos = trough_pos.start
    trough_price = data["close"].min()

    cummax = data["close"].cummax()
    intra_dd = ((data["close"] - cummax) / cummax * 100).min()
    std5 = data["std5"].dropna()
    std5_ret = data["std5_ret"].dropna()

    return {
        "start": data.index[0].strftime("%Y-%m-%d"),
        "end": data.index[-1].strftime("%Y-%m-%d"),
        "label": data.index[0].strftime("%b %Y"),
        "status": "OPEN" if is_open else "CLOSED",
        "entry_price": entry_price,
        "trough_price": trough_price,
        "exit_price": data["close"].iloc[-1],
        "duration": duration,
        "days_below": days_below,
        "days_above": duration - days_below,
        "max_dev": data["deviation_pct"].min(),
        "trough_dev": data.loc[trough_idx, "deviation_pct"],
        "dip_entry": ((trough_price - entry_price) / entry_price) * 100,
        "dip_52w": data["dip_from_52w"].min(),
        "intra_dd": intra_dd,
        "max_std5": std5.max() if len(std5) else np.nan,
        "min_std5": std5.min() if len(std5) else np.nan,
        "avg_std5": std5.mean() if len(std5) else np.nan,
        "max_std5_ret": std5_ret.max() if len(std5_ret) else np.nan,
        "min_std5_ret": std5_ret.min() if len(std5_ret) else np.nan,
        "avg_std5_ret": std5_ret.mean() if len(std5_ret) else np.nan,
        "std5_ret_at_trough": data.loc[trough_idx, "std5_ret"] if pd.notna(data.loc[trough_idx, "std5_ret"]) else np.nan,
        "rsi_at_trough": data.loc[trough_idx, "rsi14"],
        "roc_at_trough": data.loc[trough_idx, "roc20"],
        "days_to_trough": trough_pos,
        "days_trough_exit": duration - 1 - trough_pos,
    }


# ---------------------------------------------------------------------------
# Chart builders
# ---------------------------------------------------------------------------
def fig_to_html(fig):
    return pio.to_html(fig, full_html=False, include_plotlyjs=False, config={"displayModeBar": False})


def make_timeline_chart(metrics_list, t):
    labels = [m["label"] for m in metrics_list]
    durations = [m["duration"] for m in metrics_list]
    dips = [m["dip_entry"] for m in metrics_list]
    max_abs = max(abs(d) for d in dips) if dips else 1
    colors = [f"rgba(229, 57, 53, {min(abs(d) / max_abs * 0.9 + 0.1, 1):.2f})" for d in dips]

    fig = go.Figure(go.Bar(
        y=labels, x=durations, orientation="h",
        marker_color=colors,
        text=[f"{d}d" for d in durations], textposition="outside",
        textfont=dict(size=11),
    ))
    fig.update_layout(
        height=max(250, len(labels) * 38 + 60),
        margin=dict(l=80, r=40, t=10, b=10),
        xaxis_title=t["chart_duration_days"],
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family="Inter, Arial, sans-serif", size=12),
        xaxis=dict(gridcolor="#eee"),
    )
    return fig


def make_scatter_chart(metrics_list, t):
    sizes = [max(m["max_std5"], 1) if pd.notna(m["max_std5"]) else 5 for m in metrics_list]
    max_size = max(sizes) if sizes else 1
    norm_sizes = [s / max_size * 40 + 8 for s in sizes]

    fig = go.Figure(go.Scatter(
        x=[m["duration"] for m in metrics_list],
        y=[m["dip_entry"] for m in metrics_list],
        mode="markers+text",
        text=[m["label"] for m in metrics_list],
        textposition="top center", textfont=dict(size=10),
        marker=dict(
            size=norm_sizes,
            color=[m["max_dev"] for m in metrics_list],
            colorscale="Reds_r", showscale=True,
            colorbar=dict(title=t["chart_max_dev"], thickness=12, len=0.8),
            line=dict(width=1, color="#999"),
        ),
    ))
    fig.update_layout(
        height=350, margin=dict(l=60, r=80, t=10, b=50),
        xaxis_title=t["chart_duration_days"], yaxis_title=t["chart_dip_entry"],
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family="Inter, Arial, sans-serif", size=12),
        xaxis=dict(gridcolor="#f0f0f0"), yaxis=dict(gridcolor="#f0f0f0"),
    )
    return fig


def make_box_charts(metrics_list, t):
    keys = [
        ("duration", t["box_duration"]),
        ("max_dev", t["box_max_dev"]),
        ("dip_entry", t["box_dip_entry"]),
        ("dip_52w", t["box_dip_52w"]),
        ("rsi_at_trough", t["box_rsi"]),
        ("max_std5", t["box_vol"]),
    ]
    fig = go.Figure()
    for key, label in keys:
        vals = [m[key] for m in metrics_list if pd.notna(m[key])]
        fig.add_trace(go.Box(y=vals, name=label, marker_color="#E53935", boxmean=True))
    fig.update_layout(
        height=320, margin=dict(l=50, r=20, t=10, b=60),
        showlegend=False, plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family="Inter, Arial, sans-serif", size=11),
        yaxis=dict(gridcolor="#f0f0f0"),
    )
    return fig


def make_heatmap(metrics_list, t):
    keys = [
        ("duration", t["hm_duration"]), ("max_dev", t["hm_max_dev"]),
        ("trough_dev", t["hm_trough_dev"]), ("dip_entry", t["hm_dip_entry"]),
        ("dip_52w", t["hm_dip_52w"]), ("intra_dd", t["hm_intra_dd"]),
        ("max_std5", t["hm_max_vol"]), ("rsi_at_trough", t["hm_rsi"]),
        ("days_to_trough", t["hm_days_tr"]), ("days_trough_exit", t["hm_days_exit"]),
    ]
    labels = [m["label"] for m in metrics_list]
    z = []
    for m in metrics_list:
        z.append([m[k] if pd.notna(m[k]) else 0 for k, _ in keys])

    z_arr = np.array(z, dtype=float)
    z_norm = np.zeros_like(z_arr)
    for col in range(z_arr.shape[1]):
        cmin, cmax = z_arr[:, col].min(), z_arr[:, col].max()
        z_norm[:, col] = (z_arr[:, col] - cmin) / (cmax - cmin) if cmax != cmin else 0.5

    fig = go.Figure(go.Heatmap(
        z=z_norm, x=[k[1] for k in keys], y=labels,
        colorscale="RdYlGn_r", showscale=False,
        text=[[f"{z[r][c]:.1f}" for c in range(len(keys))] for r in range(len(metrics_list))],
        texttemplate="%{text}", textfont=dict(size=10),
    ))
    fig.update_layout(
        height=max(250, len(labels) * 32 + 80),
        margin=dict(l=80, r=20, t=10, b=50),
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family="Inter, Arial, sans-serif", size=11),
    )
    return fig


def make_overlay_chart(df, episodes, metrics_list, t):
    colors = [
        "#E53935", "#1E88E5", "#43A047", "#FB8C00", "#8E24AA",
        "#00897B", "#D81B60", "#3949AB", "#6D4C41", "#546E7A",
        "#C0CA33", "#00ACC1", "#F4511E", "#7CB342", "#5C6BC0",
    ]
    fig = go.Figure()
    for idx, (ep, m) in enumerate(zip(episodes, metrics_list)):
        s, e = ep["start_idx"], ep["end_idx"]
        ep_data = df.iloc[s : e + 1]
        fig.add_trace(go.Scatter(
            x=list(range(len(ep_data))), y=ep_data["deviation_pct"].values,
            name=m["label"], line=dict(color=colors[idx % len(colors)], width=2), opacity=0.8,
        ))
    fig.add_hline(y=0, line_dash="dot", line_color="#999", line_width=1)
    fig.update_layout(
        height=350, margin=dict(l=60, r=20, t=10, b=50),
        xaxis_title=t["chart_days_since"], yaxis_title=t["chart_dev_200ma"],
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family="Inter, Arial, sans-serif", size=12),
        xaxis=dict(gridcolor="#f0f0f0"), yaxis=dict(gridcolor="#f0f0f0"),
        legend=dict(font=dict(size=10)),
    )
    return fig


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def metric_card(label, median_val, min_val, max_val, unit, color, t, secondary=None):
    """Generate a stat card with median/min/max for one indicator.
    secondary: optional dict {"label": ..., "value": ...} shown below the min/max row.
    """
    secondary_html = ""
    if secondary:
        secondary_html = f"""
      <div class="metric-secondary">
        <span class="metric-secondary-val">{secondary["value"]}{unit}</span>
        <span class="metric-secondary-lbl">{secondary["label"]}</span>
      </div>"""
    return f"""
    <div class="metric-card" style="border-top: 3px solid {color}">
      <div class="metric-title">{label}</div>
      <div class="metric-main" style="color:{color}">{median_val}{unit}</div>
      <div class="metric-sublabel">{t["card_median"]}</div>
      <div class="metric-range">
        <div class="metric-range-item">
          <span class="metric-range-val">{min_val}{unit}</span>
          <span class="metric-range-lbl">{t["card_min"]}</span>
        </div>
        <div class="metric-range-item">
          <span class="metric-range-val">{max_val}{unit}</span>
          <span class="metric-range-lbl">{t["card_max"]}</span>
        </div>
      </div>{secondary_html}
    </div>"""


# ---------------------------------------------------------------------------
# Main HTML builder
# ---------------------------------------------------------------------------
def generate_infographic(db_path, ticker="QQQ", min_duration=5, lang="en"):
    t = TRANSLATIONS[lang]
    font_import = (
        "https://fonts.googleapis.com/css2?family=Noto+Sans+SC:wght@300;400;500;600;700;800&family=Inter:wght@300;400;500;600;700;800&display=swap"
        if lang == "zh" else
        "https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap"
    )
    font_family = "'Noto Sans SC', 'Inter', Arial, sans-serif" if lang == "zh" else "'Inter', Arial, sans-serif"

    print(f"Loading {ticker} data...")
    df = load_data(db_path, ticker)
    df = compute_features(df)
    episodes = identify_episodes(df)
    episodes = [ep for ep in episodes if (ep["end_idx"] - ep["start_idx"] + 1) >= min_duration]

    metrics_list = [episode_metrics(df, ep) for ep in episodes]
    n_eps = len(metrics_list)

    date_range = f"{df.index[0].strftime('%Y-%m')} - {df.index[-1].strftime('%Y-%m')}"
    last_date = df.index[-1].strftime("%Y-%m-%d")
    n_days = len(df)

    # Compute median/min/max for the 7 key indicators
    def _stats(key):
        vals = [m[key] for m in metrics_list if pd.notna(m[key])]
        return (float(np.median(vals)), float(np.min(vals)), float(np.max(vals))) if vals else (0, 0, 0)

    s_duration = _stats("duration")
    s_days_tr = _stats("days_to_trough")
    s_days_exit = _stats("days_trough_exit")
    s_dip_entry = _stats("dip_entry")
    s_dip_52w = _stats("dip_52w")
    s_max_dev = _stats("max_dev")
    s_std5_ret = _stats("std5_ret_at_trough")
    s_std5_ret_max = _stats("max_std5_ret")

    print("Building charts...")
    timeline_html = fig_to_html(make_timeline_chart(metrics_list, t))
    scatter_html = fig_to_html(make_scatter_chart(metrics_list, t))
    box_html = fig_to_html(make_box_charts(metrics_list, t))
    heatmap_html = fig_to_html(make_heatmap(metrics_list, t))
    overlay_html = fig_to_html(make_overlay_chart(df, episodes, metrics_list, t))

    ep_rows = ""
    for i, m in enumerate(metrics_list):
        tag = ' <span class="badge-open">OPEN</span>' if m["status"] == "OPEN" else ""
        ep_rows += f"""
        <tr>
          <td>{i+1}</td>
          <td>{m['start']} to {m['end']}{tag}</td>
          <td>{m['duration']}</td>
          <td>{m['days_below']}/{m['days_above']}</td>
          <td>{m['dip_entry']:.1f}%</td>
          <td>{m['max_dev']:.1f}%</td>
          <td>{m['trough_dev']:.1f}%</td>
          <td>{m['dip_52w']:.1f}%</td>
          <td>{m['max_std5']:.1f}</td>
          <td>{m['std5_ret_at_trough']:.2f}</td>
          <td>{m['max_std5_ret']:.2f}</td>
          <td>{m['rsi_at_trough']:.1f}</td>
          <td>{m['days_to_trough']}</td>
          <td>{m['days_trough_exit']}</td>
        </tr>"""

    html_lang = "zh-CN" if lang == "zh" else "en"
    days_unit = t["days"]

    html = f"""<!DOCTYPE html>
<html lang="{html_lang}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{t["page_title"]}</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  @import url('{font_import}');
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{
    font-family: {font_family};
    background: #f5f5f5; color: #212121;
    -webkit-print-color-adjust: exact; print-color-adjust: exact;
  }}
  .page {{ max-width: 1200px; margin: 0 auto; background: white; box-shadow: 0 2px 20px rgba(0,0,0,0.08); }}
  .header {{
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    color: white; padding: 48px 60px 40px; position: relative; overflow: hidden;
  }}
  .header::after {{
    content: ''; position: absolute; top: -50%; right: -10%;
    width: 400px; height: 400px;
    background: radial-gradient(circle, rgba(229,57,53,0.15) 0%, transparent 70%);
    border-radius: 50%;
  }}
  .header h1 {{ font-size: 42px; font-weight: 800; letter-spacing: -1px; margin-bottom: 8px; position: relative; z-index: 1; }}
  .header h1 span {{ color: #ef5350; }}
  .header .subtitle {{ font-size: 16px; font-weight: 300; color: rgba(255,255,255,0.7); position: relative; z-index: 1; }}
  .header .date-badge {{
    display: inline-block; background: rgba(255,255,255,0.12); border: 1px solid rgba(255,255,255,0.2);
    border-radius: 20px; padding: 6px 16px; font-size: 12px; font-weight: 500;
    margin-top: 16px; color: rgba(255,255,255,0.85); position: relative; z-index: 1;
  }}
  .content {{ padding: 40px 60px 60px; }}
  .cards-header {{
    display: flex; align-items: center; justify-content: space-between;
    margin-bottom: 20px;
  }}
  .cards-header .ep-count {{
    background: #1a1a2e; color: white; border-radius: 8px;
    padding: 12px 24px; font-size: 14px; font-weight: 600;
  }}
  .cards-header .ep-count span {{ font-size: 28px; font-weight: 800; margin-right: 6px; }}
  .cards-grid {{
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-bottom: 40px;
  }}
  .metric-card {{
    background: #fafafa; border: 1px solid #eee; border-radius: 12px;
    padding: 18px 16px; text-align: center; transition: box-shadow 0.2s;
  }}
  .metric-card:hover {{ box-shadow: 0 4px 12px rgba(0,0,0,0.06); }}
  .metric-title {{
    font-size: 11px; font-weight: 600; color: #616161; text-transform: uppercase;
    letter-spacing: 0.4px; margin-bottom: 10px;
  }}
  .metric-main {{ font-size: 30px; font-weight: 800; line-height: 1.1; }}
  .metric-sublabel {{ font-size: 10px; color: #9e9e9e; text-transform: uppercase; letter-spacing: 0.5px; margin: 4px 0 12px; }}
  .metric-range {{
    display: flex; justify-content: space-around; border-top: 1px solid #eee; padding-top: 10px;
  }}
  .metric-range-item {{ text-align: center; }}
  .metric-range-val {{ display: block; font-size: 14px; font-weight: 600; color: #424242; }}
  .metric-range-lbl {{ display: block; font-size: 9px; color: #9e9e9e; text-transform: uppercase; letter-spacing: 0.3px; }}
  .metric-secondary {{ border-top: 1px dashed #e0e0e0; margin-top: 10px; padding-top: 8px; text-align: center; }}
  .metric-secondary-val {{ font-size: 14px; font-weight: 600; color: #757575; }}
  .metric-secondary-lbl {{ font-size: 9px; color: #9e9e9e; text-transform: uppercase; letter-spacing: 0.3px; margin-left: 6px; }}
  .section {{ margin-bottom: 36px; }}
  .section-title {{ font-size: 18px; font-weight: 700; color: #1a1a2e; margin-bottom: 16px; padding-bottom: 8px; border-bottom: 2px solid #E53935; display: inline-block; }}
  .section-desc {{ font-size: 13px; color: #757575; margin-bottom: 12px; line-height: 1.5; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 30px; }}
  .data-table {{ width: 100%; border-collapse: collapse; font-size: 11px; }}
  .data-table th {{ background: #37474F; color: white; padding: 8px 6px; text-align: center; font-weight: 600; font-size: 10px; text-transform: uppercase; letter-spacing: 0.3px; }}
  .data-table td {{ padding: 7px 6px; text-align: center; border-bottom: 1px solid #eee; }}
  .data-table tr:hover td {{ background: #fff8f8; }}
  .badge-open {{ background: #E53935; color: white; font-size: 9px; font-weight: 600; padding: 2px 6px; border-radius: 4px; margin-left: 4px; }}
  .footer {{ background: #fafafa; border-top: 1px solid #eee; padding: 20px 60px; text-align: center; font-size: 11px; color: #9e9e9e; }}
  .footer strong {{ color: #616161; }}
  .def-box {{ background: #f8f9fa; border-left: 4px solid #1a1a2e; border-radius: 0 8px 8px 0; padding: 16px 20px; margin-bottom: 32px; font-size: 13px; line-height: 1.7; color: #424242; }}
  .def-box strong {{ color: #1a1a2e; }}
  @media print {{
    body {{ background: white; }}
    .page {{ box-shadow: none; max-width: 100%; }}
    .header {{ padding: 30px 40px; }}
    .content {{ padding: 20px 40px 30px; }}
    .metric-card:hover {{ box-shadow: none; }}
  }}
</style>
</head>
<body>
<div class="page">
  <div class="header">
    <h1>{t["header_title"]}</h1>
    <div class="subtitle">{t["header_subtitle"].format(n_eps=n_eps, date_range=date_range, n_days=n_days)}</div>
    <div class="date-badge">{t["date_badge"].format(last_date=last_date)}</div>
  </div>
  <div class="content">
    <div class="def-box">
      <strong>{t["def_title"]}</strong> {t["def_body"]}
    </div>
    <div class="cards-header">
      <div class="ep-count"><span>{n_eps}</span> {t["card_total_episodes"]}</div>
    </div>
    <div class="cards-grid">
      {metric_card(t["card_duration"], f"{s_duration[0]:.0f}", f"{s_duration[1]:.0f}", f"{s_duration[2]:.0f}", t["card_unit_days"], "#1a1a2e", t)}
      {metric_card(t["card_days_to_trough"], f"{s_days_tr[0]:.0f}", f"{s_days_tr[1]:.0f}", f"{s_days_tr[2]:.0f}", t["card_unit_days"], "#FB8C00", t)}
      {metric_card(t["card_days_to_exit"], f"{s_days_exit[0]:.0f}", f"{s_days_exit[1]:.0f}", f"{s_days_exit[2]:.0f}", t["card_unit_days"], "#43A047", t)}
      {metric_card(t["card_dip_entry"], f"{s_dip_entry[0]:.1f}", f"{s_dip_entry[1]:.1f}", f"{s_dip_entry[2]:.1f}", t["card_unit_pct"], "#E53935", t)}
    </div>
    <div class="cards-grid">
      {metric_card(t["card_dip_52w"], f"{s_dip_52w[0]:.1f}", f"{s_dip_52w[1]:.1f}", f"{s_dip_52w[2]:.1f}", t["card_unit_pct"], "#E53935", t)}
      {metric_card(t["card_max_dev"], f"{s_max_dev[0]:.1f}", f"{s_max_dev[1]:.1f}", f"{s_max_dev[2]:.1f}", t["card_unit_pct"], "#8E24AA", t)}
      {metric_card(t["card_std5_ret"], f"{s_std5_ret[0]:.2f}", f"{s_std5_ret[1]:.2f}", f"{s_std5_ret[2]:.2f}", t["card_unit_pct"], "#1E88E5", t, secondary={"label": t["card_std5_ret_sub"], "value": f"{s_std5_ret_max[0]:.2f}"})}
    </div>
    <div class="section">
      <div class="section-title">{t["sec_timeline"]}</div>
      <div class="section-desc">{t["sec_timeline_desc"]}</div>
      {timeline_html}
    </div>
    <div class="two-col">
      <div class="section">
        <div class="section-title">{t["sec_scatter"]}</div>
        <div class="section-desc">{t["sec_scatter_desc"]}</div>
        {scatter_html}
      </div>
      <div class="section">
        <div class="section-title">{t["sec_box"]}</div>
        <div class="section-desc">{t["sec_box_desc"]}</div>
        {box_html}
      </div>
    </div>
    <div class="section">
      <div class="section-title">{t["sec_overlay"]}</div>
      <div class="section-desc">{t["sec_overlay_desc"]}</div>
      {overlay_html}
    </div>
    <div class="section">
      <div class="section-title">{t["sec_heatmap"]}</div>
      <div class="section-desc">{t["sec_heatmap_desc"]}</div>
      {heatmap_html}
    </div>
    <div class="section">
      <div class="section-title">{t["sec_table"]}</div>
      <table class="data-table">
        <thead><tr>
          <th>{t["th_num"]}</th><th>{t["th_period"]}</th><th>{t["th_days"]}</th><th>{t["th_below_above"]}</th>
          <th>{t["th_dip_entry"]}</th><th>{t["th_max_dev"]}</th><th>{t["th_trough_dev"]}</th>
          <th>{t["th_dip_52w"]}</th><th>{t["th_max_std5"]}</th><th>{t["th_std5_ret"]}</th><th>{t["th_std5_ret_max"]}</th><th>{t["th_rsi"]}</th>
          <th>{t["th_days_tr"]}</th><th>{t["th_tr_exit"]}</th>
        </tr></thead>
        <tbody>{ep_rows}</tbody>
      </table>
    </div>
  </div>
  <div class="footer">
    {t["footer"].format(n_days=n_days, ticker=ticker)}
  </div>
</div>
</body>
</html>"""

    output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"bear_regime_infographic_{lang}.html")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"\nInfographic ({lang}) saved to: {output_path}")
    return output_path


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    db_path = os.path.join(base_dir, "data", "market_data.db")
    # Generate both English and Chinese versions
    generate_infographic(db_path, ticker="QQQ", min_duration=5, lang="en")
    generate_infographic(db_path, ticker="QQQ", min_duration=5, lang="zh")
