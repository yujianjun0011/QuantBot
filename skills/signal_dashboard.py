"""
Weekly signal dashboard for SG banks (steady / aggressive rules, 13-week cooldown).

Run:
    py -m skills.signal_dashboard   -> output/sg_banks_signal_dashboard.html
"""
import html
import json
import os

import numpy as np
import pandas as pd
from plotly.offline import get_plotlyjs_version

from skills.bank_signals import (ADD_DESC, BANK_NAMES, CLOSE_LOC_MIN, COOLDOWN_WEEKS, EXIT_A_MAX, EXIT_A_MIN,
                                 EXIT_B_MAX, EXITS, HOLD_WEEKS, LOWER_SHADOW_MIN, MAX_PER_YEAR, PANIC_LOOKBACK,
                                 PRIMARY, RULES, VIX_RETREAT, compute, save, sector_verdict, summarize_latest,
                                 utf8_stdout)
from skills.pivot_model import TICKERS
from skills.zigzag import OUTPUT_DIR

OUT_FILE = os.path.join(OUTPUT_DIR, "sg_banks_signal_dashboard.html")
ACTION_CLASS = {
    "买入": "buy", "可补仓": "buy", "持有中": "hold", "到期卖出": "neutral", "有信号·冷却中": "warn",
    "有信号·已达年度上限": "warn", "冷却中": "muted", "像低点·条件未齐": "warn", "观望": "neutral",
}

CSS = """
:root{--bg:#f6f7f9;--card:#ffffff;--ink:#1c2430;--sub:#5d6b7c;--line:#e3e7ec;--grid:#eceff3;
--buy:#1f8a4c;--buy-bg:#e5f5ec;--hold:#2563c9;--hold-bg:#e6eefb;--warn:#a86200;--warn-bg:#fdf1de;
--bad:#c23b3b;--muted:#6b7686;--muted-bg:#eef0f3;--price:#3b4a5c;--plow:#1f8a4c;--pcrash:#d9730d;--thr:#8a94a3;
--alt:#7c4dcc;--phigh:#c23b3b}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#11151b;--card:#1a2029;--ink:#e6eaf0;
--sub:#9aa6b5;--line:#2a323d;--grid:#262d37;--buy:#4cc38a;--buy-bg:#16352a;--hold:#7aa7ff;--hold-bg:#1b2a45;
--warn:#f0a945;--warn-bg:#3a2c14;--bad:#ff7b7b;--muted:#9aa6b5;--muted-bg:#242b35;--price:#c5cfdb;--plow:#4cc38a;
--pcrash:#f39a4a;--thr:#7b8594;--alt:#b392f0;--phigh:#ff7b7b}}
:root[data-theme="dark"]{--bg:#11151b;--card:#1a2029;--ink:#e6eaf0;--sub:#9aa6b5;--line:#2a323d;--grid:#262d37;
--buy:#4cc38a;--buy-bg:#16352a;--hold:#7aa7ff;--hold-bg:#1b2a45;--warn:#f0a945;--warn-bg:#3a2c14;--bad:#ff7b7b;
--muted:#9aa6b5;--muted-bg:#242b35;--price:#c5cfdb;--plow:#4cc38a;--pcrash:#f39a4a;--thr:#7b8594;--alt:#b392f0;--phigh:#ff7b7b}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.55 -apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif}
.wrap{max-width:1200px;margin:0 auto;padding:24px 16px 48px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:28px 0 12px}h3{font-size:14px;margin:18px 0 8px}
.sub{color:var(--sub);font-size:13px}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.chip{background:var(--card);border:1px solid var(--line);border-radius:999px;padding:3px 10px;font-size:12px;color:var(--sub)}
.chip b{color:var(--ink);font-weight:600}
.grid{display:grid;gap:12px}
.g4{grid-template-columns:repeat(4,minmax(0,1fr))}.g3{grid-template-columns:repeat(3,minmax(0,1fr))}
@media (max-width:900px){.g4{grid-template-columns:repeat(2,minmax(0,1fr))}.g3{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.tile .k{color:var(--sub);font-size:12px}.tile .v{font-size:20px;font-weight:600;margin-top:2px;font-variant-numeric:tabular-nums}
.tile .n{font-size:12px;color:var(--sub);margin-top:2px}
.ok{color:var(--buy)}.no{color:var(--bad)}
.bank-head{display:flex;justify-content:space-between;align-items:flex-start;gap:8px}
.bank-name{font-size:16px;font-weight:600}.bank-px{color:var(--sub);font-size:13px;font-variant-numeric:tabular-nums}
.verdict{margin-top:10px;padding:9px 11px;border-radius:8px;background:var(--muted-bg);font-size:13px;line-height:1.6}
.verdict b{display:block;font-size:12px;color:var(--sub);font-weight:500;margin-bottom:2px}
.verdict.buy{background:var(--buy-bg)}.verdict.warn{background:var(--warn-bg)}
.sector{margin-top:16px;padding:14px 16px;border-radius:10px;border:1px solid var(--line);background:var(--card);
font-size:15.5px;line-height:1.65;font-weight:500}
.sector b{display:block;font-size:12px;color:var(--sub);font-weight:500;margin-bottom:4px}
.sector.buy{border-color:var(--buy);background:var(--buy-bg)}.sector.warn{border-color:var(--warn);background:var(--warn-bg)}
.rules{display:grid;grid-template-columns:auto 1fr;gap:6px 10px;margin-top:10px;font-size:13px;align-items:center}
.rules .k{color:var(--sub);align-self:start;padding-top:2px}
.tranche{margin-top:6px;padding:6px 8px;border-left:3px solid var(--line);font-size:12.5px;line-height:1.6}
.tranche b{font-weight:600}
.badge{border-radius:6px;padding:2px 8px;font-size:12px;font-weight:600;white-space:nowrap;display:inline-block}
.badge.buy{background:var(--buy-bg);color:var(--buy)}.badge.hold{background:var(--hold-bg);color:var(--hold)}
.badge.warn{background:var(--warn-bg);color:var(--warn)}.badge.muted{background:var(--muted-bg);color:var(--muted)}
.badge.neutral{background:var(--muted-bg);color:var(--ink)}
.metric{margin-top:12px}.metric .row{display:flex;justify-content:space-between;font-size:13px}
.metric .val{font-weight:600;font-variant-numeric:tabular-nums}
.bar{position:relative;height:8px;background:var(--grid);border-radius:4px;margin:5px 0 3px}
.bar .fill{position:absolute;left:0;top:0;bottom:0;border-radius:4px}
.metric .note{font-size:12px;color:var(--sub)}
.conds{margin-top:12px;font-size:12.5px;display:grid;grid-template-columns:auto 1fr;gap:3px 10px}
.conds .k{color:var(--sub)}
.drivers{margin-top:10px;font-size:12px;color:var(--sub)}.drivers b{color:var(--ink);font-weight:600}
.tabs{display:flex;gap:6px;margin-bottom:8px;flex-wrap:wrap}
.tab{border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:8px;padding:6px 12px;cursor:pointer;font:inherit}
.tab[aria-selected="true"]{border-color:var(--hold);color:var(--hold);font-weight:600}
.chart{height:620px}
.tbl-wrap{overflow-x:auto;border:1px solid var(--line);border-radius:10px;background:var(--card)}
table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
th,td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}
th{color:var(--sub);font-weight:500;background:var(--card)}
td.num,th.num{text-align:right}
tr:last-child td{border-bottom:none}
.pos{color:var(--buy)}.neg{color:var(--bad)}
details summary{cursor:pointer;color:var(--hold);margin:10px 0}
.stamp{margin-top:10px;padding:8px 12px;border-radius:8px;font-size:13px;background:var(--muted-bg)}
.stamp.live{background:var(--warn-bg);color:var(--warn);font-weight:600}
.foot{color:var(--sub);font-size:12px;margin-top:28px;line-height:1.7}
"""

JS = """
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
function themed(layout){
  const ink = css('--ink'), grid = css('--grid'), sub = css('--sub');
  layout.paper_bgcolor = 'rgba(0,0,0,0)'; layout.plot_bgcolor = 'rgba(0,0,0,0)';
  layout.font = Object.assign({}, layout.font, {color: ink});
  for (const k of Object.keys(layout)) if (/^[xy]axis\\d*$/.test(k)) {
    layout[k].gridcolor = grid; layout[k].linecolor = grid; layout[k].zerolinecolor = grid;
    if (layout[k].title) layout[k].title.font = {color: sub, size: 12};
  }
  if (layout.xaxis && layout.xaxis.rangeselector) {
    layout.xaxis.rangeselector.bgcolor = css('--card'); layout.xaxis.rangeselector.activecolor = css('--hold-bg');
    layout.xaxis.rangeselector.font = {color: ink};
  }
  return layout;
}
function colorize(fig){
  const map = {price: '--price', plow: '--plow', pcrash: '--pcrash', phigh: '--phigh'};
  for (const tr of fig.data) {
    if (map[tr.meta]) tr.line.color = css(map[tr.meta]);
    if (tr.meta === 'buy_primary') tr.marker.color = css('--buy');
    if (tr.meta === 'buy_alt') tr.marker.color = css('--alt');
    if (tr.meta === 'add_primary') { tr.marker.color = css('--hold'); tr.marker.line.color = css('--card'); }
  }
  for (const s of (fig.layout.shapes || [])) {
    if (s.name === 'hold') { s.fillcolor = css('--buy'); s.opacity = 0.12; }
    if (s.name === 'thr') { s.line.color = css('--thr'); }
    if (s.name === 'thr_high') { s.line.color = css('--phigh'); s.opacity = 0.6; }
  }
  return fig;
}
function fitPriceAxis(el, ev){
  let x0, x1;
  if ('xaxis.range[0]' in ev) { x0 = ev['xaxis.range[0]']; x1 = ev['xaxis.range[1]']; }
  else if ('xaxis.range' in ev) { [x0, x1] = ev['xaxis.range']; }
  else if (ev['xaxis.autorange']) { x0 = null; x1 = null; }
  else return;
  const tr = el.data[0], a = x0 ? new Date(x0) : null, b = x1 ? new Date(x1) : null;
  let lo = Infinity, hi = -Infinity;
  tr.x.forEach((d, i) => { const t = new Date(d);
    if ((!a || t >= a) && (!b || t <= b)) { lo = Math.min(lo, tr.y[i]); hi = Math.max(hi, tr.y[i]); } });
  if (isFinite(lo)) Plotly.relayout(el, {'yaxis.range': [Math.log10(lo * 0.95), Math.log10(hi * 1.05)]});
}
const rendered = {};
function show(t){
  document.querySelectorAll('.tab').forEach(b => b.setAttribute('aria-selected', b.dataset.t === t));
  document.querySelectorAll('.chart').forEach(c => c.style.display = c.id === 'chart-' + t ? 'block' : 'none');
  if (!rendered[t]) {
    const fig = colorize(JSON.parse(JSON.stringify(FIGS[t])));
    const el = document.getElementById('chart-' + t);
    Plotly.newPlot(el, fig.data, themed(fig.layout), {displaylogo:false, responsive:true})
      .then(() => el.on('plotly_relayout', ev => fitPriceAxis(el, ev)));
    rendered[t] = true;
  } else { Plotly.Plots.resize('chart-' + t); }
}
document.querySelectorAll('.tab').forEach(b => b.addEventListener('click', () => show(b.dataset.t)));
show(TICKERS[0]);
"""

ALT = [k for k in RULES if k != PRIMARY][0]


def _fmt_pct(v, digits=1, sign=True):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{v * 100:+.{digits}f}%" if sign else f"{v * 100:.{digits}f}%"


def _cls(v):
    return "pos" if v > 0 else "neg" if v < 0 else ""


def _badge(action):
    return f'<span class="badge {ACTION_CLASS.get(action, "neutral")}">{html.escape(action)}</span>'


def _bank_figure(res, t):
    w = res.weekly[res.weekly["ticker"] == t].sort_values("date")
    dates = w["date"].dt.strftime("%Y-%m-%d").tolist()
    data = [{"type": "scatter", "x": dates, "y": w["close"].round(3).tolist(), "name": "复权收盘价",
             "meta": "price", "line": {"width": 1.4}, "xaxis": "x", "yaxis": "y",
             "hovertemplate": "%{x}<br>%{y:.2f}<extra></extra>"}]
    for k, meta, symbol in [(PRIMARY, "buy_primary", "triangle-up"), (ALT, "buy_alt", "circle-open")]:
        tr = res.trades[k][res.trades[k]["ticker"] == t]
        data.append({
            "type": "scatter", "mode": "markers", "x": tr["entry"].dt.strftime("%Y-%m-%d").tolist(),
            "y": tr["entry_px"].round(3).tolist(), "name": f"{RULES[k]['name']}买入", "meta": meta,
            "marker": {"symbol": symbol, "size": 11 if k == PRIMARY else 14, "line": {"width": 2}},
            "xaxis": "x", "yaxis": "y",
            "customdata": [[p, _fmt_pct(r) + ("（未到期）" if o else "")]
                           for p, r, o in zip(tr["path"], tr["ret"], tr["open"])],
            "hovertemplate": f"{RULES[k]['name']}买入 %{{x}}<br>%{{customdata[0]}}<br>持有{HOLD_WEEKS}周：%{{customdata[1]}}<extra></extra>"})
    data += [
        {"type": "scatter", "x": dates, "y": w["p_low"].round(3).tolist(), "name": "低点概率", "meta": "plow",
         "line": {"width": 1.3}, "xaxis": "x", "yaxis": "y2", "hovertemplate": "%{x}<br>低点概率 %{y:.2f}<extra></extra>"},
        {"type": "scatter", "x": dates, "y": w["p_high"].round(3).tolist(), "name": "高点概率", "meta": "phigh",
         "line": {"width": 1.1}, "xaxis": "x", "yaxis": "y2", "hovertemplate": "%{x}<br>高点概率 %{y:.2f}<extra></extra>"},
        {"type": "scatter", "x": dates, "y": w["p_crash"].round(3).tolist(), "name": "暴跌风险", "meta": "pcrash",
         "line": {"width": 1.3}, "xaxis": "x", "yaxis": "y3", "hovertemplate": "%{x}<br>暴跌风险 %{y:.2f}<extra></extra>"},
    ]
    prim = res.trades[PRIMARY][res.trades[PRIMARY]["ticker"] == t]
    adds = prim[prim["add_date"].notna()]
    data.insert(len(data) - 3, {
        "type": "scatter", "mode": "markers", "x": adds["add_date"].dt.strftime("%Y-%m-%d").tolist(),
        "y": adds["add_px"].round(3).tolist(), "name": f"{RULES[PRIMARY]['name']}补仓", "meta": "add_primary",
        "marker": {"symbol": "diamond", "size": 10, "line": {"width": 1}}, "xaxis": "x", "yaxis": "y",
        "customdata": [[str(e.date()), f"{p:.2f}"] for e, p in zip(adds["entry"], adds["entry_px"])],
        "hovertemplate": "补仓 %{x} @ %{y:.2f}<br>第一笔 %{customdata[0]} @ %{customdata[1]}<extra></extra>"})
    shapes = [{"type": "rect", "xref": "x", "yref": "y domain", "x0": e.strftime("%Y-%m-%d"),
               "x1": x.strftime("%Y-%m-%d"), "y0": 0, "y1": 1, "line": {"width": 0}, "name": "hold", "layer": "below"}
              for e, x in zip(prim["entry"], prim["exit"])]
    for yref, thr, name, dash in [("y2", res.thresholds["low"], "thr", "dash"),
                                  ("y3", res.thresholds["crash"], "thr", "dash"),
                                  ("y2", res.thresholds["high_A"], "thr_high", "dot"),
                                  ("y2", res.thresholds["high_B"], "thr_high", "dashdot")]:
        shapes.append({"type": "line", "xref": "x domain", "x0": 0, "x1": 1, "yref": yref, "y0": thr, "y1": thr,
                       "line": {"dash": dash, "width": 1}, "name": name})
    end = w["date"].max()
    recent = w[w["date"] >= end - pd.DateOffset(years=3)]["close"]
    layout = {
        "height": 620, "margin": {"l": 56, "r": 16, "t": 36, "b": 30}, "hovermode": "x unified",
        "showlegend": True, "legend": {"orientation": "h", "y": 1.08, "x": 0},
        "xaxis": {"type": "date", "anchor": "y3",
                  "range": [(end - pd.DateOffset(years=3)).strftime("%Y-%m-%d"),
                            (end + pd.DateOffset(weeks=2)).strftime("%Y-%m-%d")],
                  "rangeselector": {"buttons": [{"count": 1, "label": "1年", "step": "year", "stepmode": "backward"},
                                                {"count": 3, "label": "3年", "step": "year", "stepmode": "backward"},
                                                {"count": 10, "label": "10年", "step": "year", "stepmode": "backward"},
                                                {"step": "all", "label": "全部"}], "x": 0, "y": 1.16}},
        "yaxis": {"domain": [0.48, 1], "type": "log", "title": {"text": "复权价（对数）"},
                  "range": [float(np.log10(recent.min() * 0.95)), float(np.log10(recent.max() * 1.05))]},
        "yaxis2": {"domain": [0.25, 0.44], "range": [0, 1], "title": {"text": "低点/高点概率"}},
        "yaxis3": {"domain": [0, 0.21], "range": [0, 1], "title": {"text": "暴跌风险"}},
        "shapes": shapes,
    }
    return {"data": data, "layout": layout}


def _market_tiles(res):
    m = res.weekly[res.weekly["date"] == res.as_of].iloc[0]
    vix_ok = m["vix_off_peak20d"] <= VIX_RETREAT
    bull = m["sti_ma40_slope8"] > 0
    peak = m["vix_lvl"] / (1 + m["vix_off_peak20d"])
    tiles = [
        ("VIX（美国前一交易日收盘）", f"{m['vix_lvl']:.1f}", f"20日高点 {peak:.1f}，较高点 {_fmt_pct(m['vix_off_peak20d'])}"),
        ("VIX 回落条件（≥15%）", "满足" if vix_ok else "未满足",
         f"需降至约 {peak * 0.85:.1f} 以下" if not vix_ok else "恐慌回落路径所需", "ok" if vix_ok else "no"),
        ("STI 相对40周均线", _fmt_pct(m["sti_dev_ma40"]), "大盘位置"),
        ("STI 40周均线（8周斜率）", f"{'向上' if bull else '向下'} {_fmt_pct(m['sti_ma40_slope8'])}",
         "恐慌回落路径要求向上", "ok" if bull else "no"),
    ]
    out = []
    for t in tiles:
        cls = f' class="v {t[3]}"' if len(t) > 3 else ' class="v"'
        out.append(f'<div class="card tile"><div class="k">{html.escape(t[0])}</div>'
                   f'<div{cls}>{html.escape(t[1])}</div><div class="n">{html.escape(t[2])}</div></div>')
    return "".join(out)


def _metric(label, value, pct, thr, passed, color_var, thr_text):
    fill = f"width:{max(0, min(1, pct)) * 100:.1f}%;background:var({color_var})"
    return (f'<div class="metric"><div class="row"><span>{label}</span>'
            f'<span class="val">{value:.2f} <span class="{"ok" if passed else "no"}">{"✓" if passed else "✗"}</span></span></div>'
            f'<div class="bar"><div class="fill" style="{fill}"></div></div>'
            f'<div class="note">历史第 {pct * 100:.0f} 百分位 · 门槛 {thr_text} {thr:.3f}</div></div>')


def _high_metric(res, r):
    """P(high) bar; it drives exits (A/B), not entries."""
    a, b = res.thresholds["high_A"], res.thresholds["high_B"]
    state = ("已达 A、B 离场门槛" if r["high_A"] else "已达 B 离场门槛" if r["high_B"] else "低于离场门槛")
    fill = f"width:{max(0, min(1, r['p_high_pct'])) * 100:.1f}%;background:var(--phigh)"
    return (f'<div class="metric"><div class="row"><span>高点概率（用于离场）</span>'
            f'<span class="val">{r["p_high"]:.2f} <span class="sub">{state}</span></span></div>'
            f'<div class="bar"><div class="fill" style="{fill}"></div></div>'
            f'<div class="note">历史第 {r["p_high_pct"] * 100:.0f} 百分位 · A 门槛 ≥ {a:.3f} · B 门槛 ≥ {b:.3f}</div></div>')


def _tranche_lines(res, t, k):
    """Open (or just-closed) tranches of rule k with their state under each exit scheme."""
    tr = res.trades[k]
    open_any = tr[[f"open_{s}" for s in EXITS]].any(axis=1)
    closed_now = np.column_stack([(tr[f"exit_{s}"] == res.as_of) & ~tr[f"open_{s}"] for s in EXITS]).any(axis=1)
    rows = tr[(tr["ticker"] == t) & (open_any | closed_now)]
    caps = {"fixed": HOLD_WEEKS, "A": EXIT_A_MAX, "B": EXIT_B_MAX}
    out = []
    for x in rows.to_dict("records"):
        parts = []
        if pd.notna(x["add_date"]):
            when = "本周" if x["add_date"] == res.as_of else str(x["add_date"].date())
            parts.append(f'<b>补仓：{when} @ {x["add_px"]:.2f}</b>（与第一笔同时卖出）')
        elif res.as_of <= x["add_until"]:
            parts.append(f'补仓观察至 {x["add_until"].date()}：收盘 &lt; {x["entry_px"]:.2f} 且低点概率 ≥ '
                         f'{res.thresholds["low"]:.3f}（可选，最多 1 笔）')
        else:
            parts.append('补仓窗口已过，未出现补仓条件')
        for s, meta in EXITS.items():
            ret = f'<span class="{_cls(x[f"ret_{s}"])}">{_fmt_pct(x[f"ret_{s}"])}</span>'
            if pd.notna(x[f"add_ret_{s}"]):
                ret += (f'，补仓 <span class="{_cls(x[f"add_ret_{s}"])}">{_fmt_pct(x[f"add_ret_{s}"])}</span>'
                        f'，合计每元 <span class="{_cls(x[f"pos_ret_{s}"])}">{_fmt_pct(x[f"pos_ret_{s}"])}</span>')
            if not x[f"open_{s}"]:
                when = "本周离场" if x[f"exit_{s}"] == res.as_of else f'{x[f"exit_{s}"].date()} 已离场'
                parts.append(f'{meta["name"]}：{when} {ret}')
            else:
                last = (x["entry"] + pd.Timedelta(weeks=caps[s])).date()
                note = {"fixed": f"{last} 到期",
                        "A": f"满{EXIT_A_MIN}周后高点概率≥{res.thresholds['high_A']:.3f}离场，最迟 {last}",
                        "B": f"高点概率≥{res.thresholds['high_B']:.3f}离场，最迟 {last}"}[s]
                parts.append(f'{meta["name"]}：持有中 {ret}（{note}）')
        out.append(f'<div class="tranche"><b>{x["entry"].date()} 买入 @ {x["entry_px"]:.2f}</b>'
                   + "".join(f"<div>{p}</div>" for p in parts) + "</div>")
    return "".join(out)


def _rule_line(res, t, r, k):
    parts = [_badge(r[f"{k}_action"])]
    if r[f"{k}_cooldown_active"]:
        parts.append(f'<span class="sub">冷却至 {r[f"{k}_cooldown_until"].date()}</span>')
    return " ".join(parts) + _tranche_lines(res, t, k)


def _bank_card(res, t):
    w = res.weekly[res.weekly["ticker"] == t].sort_values("date")
    r = w.iloc[-1]
    info = res.latest[t]
    crash_ok = r["p_crash"] < res.thresholds["crash"]
    vix_ok = r["vix_off_peak20d"] <= VIX_RETREAT
    bull = r["sti_ma40_slope8"] > 0
    v_cls = "buy" if r[f"signal_{PRIMARY}"] else "warn" if (r[f"signal_{ALT}"] or r["low_ok"]) else ""
    mark = lambda ok: "✓" if ok else "✗"

    rules_html = "".join(f'<div class="k">{RULES[k]["name"]}</div><div>{_rule_line(res, t, r, k)}</div>'
                         for k in [PRIMARY, ALT])
    conds = [
        ("主路径", f'{"满足" if r["main_path"] else "未满足"}（低点{mark(r["low_ok"])} 风险{mark(crash_ok)}）'),
        ("恐慌回落路径", f'{"满足" if r["panic_path"] else "未满足"}（近{PANIC_LOOKBACK}周低点{mark(r["low_recent"])} '
                         f'VIX回落{mark(vix_ok)} 均线向上{mark(bull)}）'),
        ("周内反转", f'{"出现" if r["reversal"] else "未出现"}（收盘位置 {r["close_loc"] * 100:.0f}%，'
                     f'下影线 {r["lower_shadow"] * 100:.0f}%）'),
    ]
    conds_html = "".join(f'<div class="k">{k}</div><div>{v}</div>' for k, v in conds)

    def drv(items):
        return "，".join(f'{html.escape(d["label"])}' for d in items[:3]) or "—"

    return (f'<div class="card"><div class="bank-head"><div><div class="bank-name">{html.escape(BANK_NAMES[t])}</div>'
            f'<div class="bank-px">{t} · 收盘 {r["close"]:.2f}</div></div></div>'
            f'<div class="verdict {v_cls}"><b>综合论断（只看信号，不考虑冷却期与持仓）</b>{html.escape(r["verdict"])}</div>'
            f'<div class="rules">{rules_html}</div>'
            + _metric("低点概率", r["p_low"], r["p_low_pct"], res.thresholds["low"], bool(r["low_ok"]), "--plow", "≥")
            + _metric("暴跌风险", r["p_crash"], r["p_crash_pct"], res.thresholds["crash"], bool(crash_ok), "--pcrash", "<")
            + _high_metric(res, r)
            + f'<div class="conds">{conds_html}</div>'
            f'<div class="drivers"><b>推高低点概率：</b>{drv([d for d in info["drivers_low"] if d["contribution"] > 0])}<br>'
            f'<b>推高暴跌风险：</b>{drv([d for d in info["drivers_crash"] if d["contribution"] > 0])}</div></div>')


def _recent_table(res, weeks=12):
    w = res.weekly
    dates = sorted(w["date"].unique())[-weeks:][::-1]
    head = "".join(f'<th>{html.escape(BANK_NAMES[t])}</th>' for t in TICKERS)
    rows = []
    for d in dates:
        cells = []
        for t in TICKERS:
            r = w[(w["date"] == d) & (w["ticker"] == t)].iloc[0]
            flags = "".join(s for s, ok in [("主", r["main_path"]), ("恐", r["panic_path"]), ("反", r["reversal"])] if ok)
            cells.append(f'<td>{_badge(r[f"{PRIMARY}_action"])} <span class="sub">{r["p_low"]:.2f} / {r["p_crash"]:.2f}'
                         f' / {r["p_high"]:.2f}{" · " + flags if flags else ""}</span></td>')
        rows.append(f'<tr><td>{pd.Timestamp(d).date()}</td>{"".join(cells)}</tr>')
    return (f'<div class="tbl-wrap"><table><thead><tr><th>周</th>{head}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>'
            f'<div class="sub" style="margin-top:6px">每格：{RULES[PRIMARY]["name"]}状态，低点概率 / 暴跌风险 / 高点概率；'
            '标记“主”=主路径满足，“恐”=恐慌回落路径满足，“反”=周内反转</div>')


def _perf_summary(res):
    rows = []
    for k in [PRIMARY, ALT]:
        tr = res.trades[k]
        for s, meta in EXITS.items():
            done = tr[~tr[f"open_{s}"]]
            for name, mask in [("2008–2019", done["entry"] < "2020-01-01"),
                               ("2020 至今", done["entry"] >= "2020-01-01")]:
                d = done[mask]
                ret = d[f"ret_{s}"]
                add, pos = d[f"add_ret_{s}"].dropna(), d[f"pos_ret_{s}"]
                rows.append(f'<tr><td>{RULES[k]["name"]}</td><td>{meta["name"]}</td><td>{name}</td>'
                            f'<td class="num">{len(d)}</td><td class="num">{d[f"weeks_{s}"].mean():.1f}</td>'
                            f'<td class="num {_cls(ret.mean())}">{_fmt_pct(ret.mean())}</td>'
                            f'<td class="num">{(ret > 0).mean() * 100:.0f}%</td>'
                            f'<td class="num neg">{_fmt_pct(ret.min())}</td>'
                            f'<td class="num pos">{_fmt_pct(ret.max())}</td>'
                            f'<td class="num">{len(add)}</td>'
                            f'<td class="num {_cls(add.mean()) if len(add) else ""}">{_fmt_pct(add.mean()) if len(add) else "—"}</td>'
                            f'<td class="num {_cls(pos.mean())}">{_fmt_pct(pos.mean())}</td>'
                            f'<td class="num neg">{_fmt_pct(pos.min())}</td></tr>')
    return ('<div class="tbl-wrap"><table><thead><tr><th>进场规则</th><th>离场方式</th><th>时段</th>'
            '<th class="num">已完成交易</th><th class="num">平均持有（周）</th><th class="num">单笔平均</th>'
            '<th class="num">胜率</th><th class="num">最差</th><th class="num">最好</th>'
            '<th class="num">补仓次数</th><th class="num">补仓平均</th><th class="num">含补仓·每元平均</th>'
            '<th class="num">含补仓·最差</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>'
            '<div class="sub" style="margin-top:6px">冷却期从买入日起算，与离场方式无关；A 方案持有较久时可能与下一笔买入重叠（分批加仓）。'
            '补仓与第一笔同时卖出；“每元”= 该持仓总盈亏 ÷ 投入笔数。</div>')


def _trade_table(df, as_of):
    head = ('<thead><tr><th>买入周</th><th>银行</th><th>路径</th><th class="num">买入价（复权）</th><th>补仓</th>'
            + "".join(f'<th class="num">{m["name"]}</th>' for m in EXITS.values())
            + '<th class="num">持仓前8周最大浮亏</th></tr></thead>')
    rows = []
    for x in df.sort_values("entry", ascending=False).to_dict("records"):
        cells = []
        for s in EXITS:
            tag = "（持有中）" if x[f"open_{s}"] else f'（{x[f"weeks_{s}"]}周）'
            cells.append(f'<td class="num {_cls(x[f"ret_{s}"])}">{_fmt_pct(x[f"ret_{s}"])}'
                         f'<span class="sub">{tag}</span></td>')
        add = f'{x["add_date"].date()} @ {x["add_px"]:.2f}' if pd.notna(x["add_date"]) else "—"
        rows.append(f'<tr><td>{x["entry"].date()}</td><td>{html.escape(BANK_NAMES[x["ticker"]])}</td>'
                    f'<td>{html.escape(x["path"])}</td><td class="num">{x["entry_px"]:.2f}</td>'
                    f'<td>{add}</td>{"".join(cells)}'
                    f'<td class="num neg">{_fmt_pct(x["mae"])}</td></tr>')
    return f'<div class="tbl-wrap"><table>{head}<tbody>{"".join(rows)}</tbody></table></div>'


def _trades_section(res):
    out = []
    for k in [PRIMARY, ALT]:
        tr = res.trades[k]
        recent, older = tr[tr["entry"] >= "2020-01-01"], tr[tr["entry"] < "2020-01-01"]
        out.append(f'<h3>{RULES[k]["name"]}：2020 至今（{len(recent)} 笔）</h3>{_trade_table(recent, res.as_of)}'
                   f'<details><summary>展开 {RULES[k]["name"]} 2008–2019 年交易（{len(older)} 笔）</summary>'
                   f'{_trade_table(older, res.as_of)}</details>')
    return "".join(out)


def build(res, stamp=None):
    """stamp: optional (css class, text) banner, e.g. for an intraday live update."""
    figs = {t: _bank_figure(res, t) for t in TICKERS}
    tabs = "".join(f'<button class="tab" data-t="{t}">{html.escape(BANK_NAMES[t])}</button>' for t in TICKERS)
    charts = "".join(f'<div class="chart" id="chart-{t}"></div>' for t in TICKERS)
    thr = res.thresholds
    last = res.weekly[res.weekly["date"] == res.as_of]
    s_cls = ("buy" if last[f"signal_{PRIMARY}"].any()
             else "warn" if (last[f"signal_{ALT}"] | last["low_ok"] | last["low_recent"]).any() else "")
    sector_html = (f'<div class="sector {s_cls}"><b>板块综合论断（三家银行 · 只看信号，不考虑冷却期与持仓）</b>'
                   f'{html.escape(sector_verdict(last, thr))}</div>')
    chips = [
        f"<b>主路径</b> 低点概率 ≥ {thr['low']:.3f} 且 暴跌风险 < {thr['crash']:.3f}",
        f"<b>恐慌回落路径</b> 近{PANIC_LOOKBACK}周低点达标 + VIX 较20日高点回落 ≥{-VIX_RETREAT:.0%} + STI 40周均线向上",
        f"<b>周内反转</b> 收盘位于周内区间上半部（≥{CLOSE_LOC_MIN:.0%}）或下影线 ≥ {LOWER_SHADOW_MIN:.0%}",
        f"<b>{RULES[PRIMARY]['name']}</b> {RULES[PRIMARY]['desc']}",
        f"<b>{RULES[ALT]['name']}</b> {RULES[ALT]['desc']}",
        f"冷却 {COOLDOWN_WEEKS} 周 · 每家每年 ≤ {MAX_PER_YEAR} 次 · 成本 0.3%",
        f"<b>补仓（可选）</b> {ADD_DESC}",
    ] + [f"<b>离场·{m['name']}</b> {m['desc']}" for m in EXITS.values()]
    page = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>新加坡银行信号看板</title><style>{CSS}</style>
<script src="https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js"></script></head>
<body><div class="wrap">
<h1>新加坡银行股 · 周度买入信号</h1>
<div class="sub">数据截至 {res.as_of.date()}（周五收盘）· 主规则：{RULES[PRIMARY]['name']} · 并列参考：{RULES[ALT]['name']}</div>
{f'<div class="stamp {stamp[0]}">{html.escape(stamp[1])}</div>' if stamp else ""}
{sector_html}
<div class="chips">{"".join(f'<span class="chip">{c}</span>' for c in chips)}</div>
<h2>市场环境</h2><div class="grid g4">{_market_tiles(res)}</div>
<h2>本周状态</h2><div class="grid g3">{"".join(_bank_card(res, t) for t in TICKERS)}</div>
<h2>走势与概率</h2><div class="tabs" role="tablist">{tabs}</div>
<div class="card" style="padding:8px">{charts}</div>
<div class="sub" style="margin-top:6px">绿色三角为{RULES[PRIMARY]['name']}买入（浅绿色区域为固定 {HOLD_WEEKS} 周持有期），紫色圆圈为{RULES[ALT]['name']}买入，蓝色菱形为{RULES[PRIMARY]['name']}补仓；灰色虚线为低点概率 / 暴跌风险门槛，红色点线、点划线为高点概率 A、B 离场门槛。</div>
<h2>最近 12 周</h2>{_recent_table(res)}
<h2>规则回测表现</h2>{_perf_summary(res)}
<h2>交易记录</h2>{_trades_section(res)}
<div class="foot">
<b>说明</b><br>
· 低点概率：逻辑回归模型估计“本周处于 10% ZigZag 低点区”的概率，用 3 年滚动百分位特征，每年 1 月只用当时已知的数据重新训练。<br>
· 暴跌风险：逻辑回归模型估计“未来 {HOLD_WEEKS} 周内最低价较本周收盘再跌 ≥10%”的概率，用标准化后的原始特征；绝对数值偏高，主要用于排序。<br>
· 高点概率：同一方法训练的“本周处于 10% ZigZag 高点区”模型；单独使用时没有卖出价值，只用于已有买入后的离场判断（A、B 门槛为 2008–2019 年分数的前 10%、前 20%）。<br>
· VIX 与美债收益率取美国前一交易日收盘（美国 D 日收盘视为新加坡 D+1 日起已知，盘中更新与回测口径一致）；VIX 高点取过去 20 个交易日的日线最高值。<br>
· 门槛按 2008–2019 年的模型分数固定；恐慌回落路径的均线条件和日线高点定义是参考 2020 年后数据加入的，2020 年后结果并非严格的样本外。<br>
· 补仓：第一笔买入后的冷却期内，价格跌破第一笔买入价且低点概率仍在前 10% 时可再买一笔（可选，最多 1 笔），与第一笔同时卖出；追高加仓在回测中会拉低收益、加大最差亏损，因此不提示。补仓样本较少（2008–2019 年约 7–10 次，2020 年后 1–2 次）。<br>
· 综合论断只依据本周信号条件，不考虑冷却期、年度次数和持仓。历史百分位为与 2008 年以来、截至该周的全部模型分数比较。价格为股息复权价。<br>
· 本看板是模型规则的机械输出，用于研究，不构成投资建议。
</div></div>
<script>const FIGS = {json.dumps(figs, ensure_ascii=False)}; const TICKERS = {json.dumps(TICKERS)};</script>
<script>{JS}</script></body></html>"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        f.write(page)
    return OUT_FILE


def main():
    utf8_stdout()
    res = compute()
    save(res)
    print(summarize_latest(res))
    print(f"\nDashboard: {build(res)}")


if __name__ == "__main__":
    main()
