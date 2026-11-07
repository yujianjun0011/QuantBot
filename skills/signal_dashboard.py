"""
Weekly signal dashboard for SG banks (rule R4b + 13-week cooldown).

Run:
    py -m skills.signal_dashboard   -> output/sg_banks_signal_dashboard.html
"""
import html
import json
import os

import numpy as np
import pandas as pd
from plotly.offline import get_plotlyjs_version

from skills.bank_signals import (BANK_NAMES, COOLDOWN_WEEKS, HOLD_WEEKS, MAX_PER_YEAR, PANIC_LOOKBACK,
                                 VIX_RETREAT, compute, save, summarize_latest, utf8_stdout)
from skills.pivot_model import TICKERS
from skills.zigzag import OUTPUT_DIR

OUT_FILE = os.path.join(OUTPUT_DIR, "sg_banks_signal_dashboard.html")
ACTION_CLASS = {
    "买入": "buy", "持有中": "hold", "到期卖出": "neutral", "有信号·冷却中": "warn",
    "有信号·已达年度上限": "warn", "冷却中": "muted", "像低点·风险偏高": "warn", "观望": "neutral",
}

CSS = """
:root{--bg:#f6f7f9;--card:#ffffff;--ink:#1c2430;--sub:#5d6b7c;--line:#e3e7ec;--grid:#eceff3;
--buy:#1f8a4c;--buy-bg:#e5f5ec;--hold:#2563c9;--hold-bg:#e6eefb;--warn:#a86200;--warn-bg:#fdf1de;
--bad:#c23b3b;--muted:#6b7686;--muted-bg:#eef0f3;--price:#3b4a5c;--plow:#1f8a4c;--pcrash:#d9730d;--thr:#8a94a3}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#11151b;--card:#1a2029;--ink:#e6eaf0;
--sub:#9aa6b5;--line:#2a323d;--grid:#262d37;--buy:#4cc38a;--buy-bg:#16352a;--hold:#7aa7ff;--hold-bg:#1b2a45;
--warn:#f0a945;--warn-bg:#3a2c14;--bad:#ff7b7b;--muted:#9aa6b5;--muted-bg:#242b35;--price:#c5cfdb;--plow:#4cc38a;
--pcrash:#f39a4a;--thr:#7b8594}}
:root[data-theme="dark"]{--bg:#11151b;--card:#1a2029;--ink:#e6eaf0;--sub:#9aa6b5;--line:#2a323d;--grid:#262d37;
--buy:#4cc38a;--buy-bg:#16352a;--hold:#7aa7ff;--hold-bg:#1b2a45;--warn:#f0a945;--warn-bg:#3a2c14;--bad:#ff7b7b;
--muted:#9aa6b5;--muted-bg:#242b35;--price:#c5cfdb;--plow:#4cc38a;--pcrash:#f39a4a;--thr:#7b8594}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.55 -apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif}
.wrap{max-width:1200px;margin:0 auto;padding:24px 16px 48px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:28px 0 12px}
.sub{color:var(--sub);font-size:13px}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.chip{background:var(--card);border:1px solid var(--line);border-radius:999px;padding:3px 10px;font-size:12px;color:var(--sub)}
.grid{display:grid;gap:12px}
.g4{grid-template-columns:repeat(4,minmax(0,1fr))}.g3{grid-template-columns:repeat(3,minmax(0,1fr))}
@media (max-width:900px){.g4{grid-template-columns:repeat(2,minmax(0,1fr))}.g3{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.tile .k{color:var(--sub);font-size:12px}.tile .v{font-size:20px;font-weight:600;margin-top:2px;font-variant-numeric:tabular-nums}
.tile .n{font-size:12px;color:var(--sub);margin-top:2px}
.ok{color:var(--buy)}.no{color:var(--bad)}
.bank-head{display:flex;justify-content:space-between;align-items:flex-start;gap:8px}
.bank-name{font-size:16px;font-weight:600}.bank-px{color:var(--sub);font-size:13px;font-variant-numeric:tabular-nums}
.badge{border-radius:6px;padding:3px 9px;font-size:13px;font-weight:600;white-space:nowrap}
.badge.buy{background:var(--buy-bg);color:var(--buy)}.badge.hold{background:var(--hold-bg);color:var(--hold)}
.badge.warn{background:var(--warn-bg);color:var(--warn)}.badge.muted{background:var(--muted-bg);color:var(--muted)}
.badge.neutral{background:var(--muted-bg);color:var(--ink)}
.metric{margin-top:12px}.metric .row{display:flex;justify-content:space-between;font-size:13px}
.metric .val{font-weight:600;font-variant-numeric:tabular-nums}
.bar{position:relative;height:8px;background:var(--grid);border-radius:4px;margin:5px 0 3px;overflow:visible}
.bar .fill{position:absolute;left:0;top:0;bottom:0;border-radius:4px}
.bar .thr{position:absolute;top:-3px;bottom:-3px;width:2px;background:var(--ink);opacity:.55}
.metric .note{font-size:12px;color:var(--sub)}
.kv{display:grid;grid-template-columns:auto 1fr;gap:3px 10px;font-size:13px;margin-top:12px}
.kv .k{color:var(--sub)}
.drivers{margin-top:10px;font-size:12px;color:var(--sub)}.drivers b{color:var(--ink);font-weight:600}
.tabs{display:flex;gap:6px;margin-bottom:8px;flex-wrap:wrap}
.tab{border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:8px;padding:6px 12px;cursor:pointer;font:inherit}
.tab[aria-selected="true"]{border-color:var(--hold);color:var(--hold);font-weight:600}
.chart{height:620px}
.tbl-wrap{overflow-x:auto;border:1px solid var(--line);border-radius:10px;background:var(--card)}
table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
th,td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}
th{color:var(--sub);font-weight:500;background:var(--card);position:sticky;top:0}
td.num,th.num{text-align:right}
tr:last-child td{border-bottom:none}
.pos{color:var(--buy)}.neg{color:var(--bad)}
details summary{cursor:pointer;color:var(--hold);margin:10px 0}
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
  for (const tr of fig.data) {
    if (tr.meta === 'price') tr.line.color = css('--price');
    if (tr.meta === 'plow') tr.line.color = css('--plow');
    if (tr.meta === 'pcrash') tr.line.color = css('--pcrash');
    if (tr.meta === 'buy') tr.marker.color = css('--buy');
  }
  for (const s of (fig.layout.shapes || [])) {
    if (s.name === 'hold') { s.fillcolor = css('--buy'); s.opacity = 0.12; }
    if (s.name === 'thr') { s.line.color = css('--thr'); }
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


def _fmt_pct(v, digits=1, sign=True):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{v * 100:+.{digits}f}%" if sign else f"{v * 100:.{digits}f}%"


def _cls(v):
    return "pos" if v > 0 else "neg" if v < 0 else ""


def _bank_figure(res, t):
    w = res.weekly[res.weekly["ticker"] == t].sort_values("date")
    tr = res.trades[res.trades["ticker"] == t]
    dates = w["date"].dt.strftime("%Y-%m-%d").tolist()
    buys = tr.assign(d=tr["entry"].dt.strftime("%Y-%m-%d"))
    data = [
        {"type": "scatter", "x": dates, "y": w["close"].round(3).tolist(), "name": "复权收盘价", "meta": "price",
         "line": {"width": 1.4}, "xaxis": "x", "yaxis": "y",
         "hovertemplate": "%{x}<br>%{y:.2f}<extra></extra>"},
        {"type": "scatter", "mode": "markers", "x": buys["d"].tolist(), "y": buys["entry_px"].round(3).tolist(),
         "name": "规则买入", "meta": "buy", "marker": {"symbol": "triangle-up", "size": 11},
         "xaxis": "x", "yaxis": "y",
         "customdata": [[p, _fmt_pct(r) + ("（未到期）" if o else "")]
                        for p, r, o in zip(buys["path"], buys["ret"], buys["open"])],
         "hovertemplate": "买入 %{x}<br>%{customdata[0]}<br>持有8周：%{customdata[1]}<extra></extra>"},
        {"type": "scatter", "x": dates, "y": w["p_low"].round(3).tolist(), "name": "低点概率", "meta": "plow",
         "line": {"width": 1.3}, "xaxis": "x", "yaxis": "y2",
         "hovertemplate": "%{x}<br>低点概率 %{y:.2f}<extra></extra>"},
        {"type": "scatter", "x": dates, "y": w["p_crash"].round(3).tolist(), "name": "暴跌风险", "meta": "pcrash",
         "line": {"width": 1.3}, "xaxis": "x", "yaxis": "y3",
         "hovertemplate": "%{x}<br>暴跌风险 %{y:.2f}<extra></extra>"},
    ]
    shapes = [{"type": "rect", "xref": "x", "yref": "y domain", "x0": e.strftime("%Y-%m-%d"),
               "x1": x.strftime("%Y-%m-%d"), "y0": 0, "y1": 1, "line": {"width": 0}, "name": "hold",
               "layer": "below"} for e, x in zip(tr["entry"], tr["exit"])]
    for yref, thr in [("y2", res.thresholds["low"]), ("y3", res.thresholds["crash"])]:
        shapes.append({"type": "line", "xref": "x domain", "x0": 0, "x1": 1, "yref": yref, "y0": thr, "y1": thr,
                       "line": {"dash": "dash", "width": 1}, "name": "thr"})
    end = w["date"].max()
    recent = w[w["date"] >= end - pd.DateOffset(years=3)]["close"]
    y_range = [float(np.log10(recent.min() * 0.95)), float(np.log10(recent.max() * 1.05))]
    layout = {
        "height": 620, "margin": {"l": 56, "r": 16, "t": 36, "b": 30}, "hovermode": "x unified",
        "showlegend": True, "legend": {"orientation": "h", "y": 1.08, "x": 0},
        "xaxis": {"type": "date", "anchor": "y3", "range": [(end - pd.DateOffset(years=3)).strftime("%Y-%m-%d"),
                                                            (end + pd.DateOffset(weeks=2)).strftime("%Y-%m-%d")],
                  "rangeselector": {"buttons": [{"count": 1, "label": "1年", "step": "year", "stepmode": "backward"},
                                                {"count": 3, "label": "3年", "step": "year", "stepmode": "backward"},
                                                {"count": 10, "label": "10年", "step": "year", "stepmode": "backward"},
                                                {"step": "all", "label": "全部"}], "x": 0, "y": 1.16}},
        "yaxis": {"domain": [0.48, 1], "type": "log", "range": y_range, "title": {"text": "复权价（对数）"}},
        "yaxis2": {"domain": [0.25, 0.44], "range": [0, 1], "title": {"text": "低点概率"}},
        "yaxis3": {"domain": [0, 0.21], "range": [0, 1], "title": {"text": "暴跌风险"}},
        "shapes": shapes,
    }
    return {"data": data, "layout": layout}


def _market_tiles(res):
    m = res.weekly[res.weekly["date"] == res.as_of].iloc[0]
    vix_ok = m["vix_off_peak4"] <= VIX_RETREAT
    bull = m["sti_ma40_slope8"] > 0
    tiles = [
        ("VIX", f"{m['vix_lvl']:.1f}", f"较4周高点 {_fmt_pct(m['vix_off_peak4'])}"),
        ("VIX 回落条件（≥15%）", "满足" if vix_ok else "未满足", "恐慌回落路径所需", "ok" if vix_ok else "no"),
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


def _bank_card(res, t):
    w = res.weekly[res.weekly["ticker"] == t].sort_values("date")
    r = w.iloc[-1]
    low_recent = bool(w["low_ok"].tail(PANIC_LOOKBACK).any())
    vix_ok = r["vix_off_peak4"] <= VIX_RETREAT
    bull = r["sti_ma40_slope8"] > 0
    crash_ok = r["p_crash"] < res.thresholds["crash"]
    action = r["action"]
    info = res.latest[t]

    kv = [("主路径", f'{"满足" if r["main_path"] else "未满足"}（低点{"✓" if r["low_ok"] else "✗"} 风险{"✓" if crash_ok else "✗"}）'),
          ("恐慌回落路径", f'{"满足" if r["panic_path"] else "未满足"}（近3周低点{"✓" if low_recent else "✗"} '
                         f'VIX回落{"✓" if vix_ok else "✗"} 均线向上{"✓" if bull else "✗"}）'),
          ("冷却期", f'至 {r["cooldown_until"].date()}' if r["cooldown_active"] else "无")]
    ot = info["open_trade"]
    if ot:
        ret_now = ot["ret"]
        exit_plan = (ot["entry"] + pd.Timedelta(weeks=HOLD_WEEKS)).date()
        kv.append(("规则持仓", f'{ot["entry"].date()} 买入 @ {ot["entry_px"]:.2f}，'
                              f'<span class="{_cls(ret_now)}">{_fmt_pct(ret_now)}</span>（含成本），计划 {exit_plan} 卖出'))
    kv_html = "".join(f'<div class="k">{html.escape(k)}</div><div>{v}</div>' for k, v in kv)

    def drv(items):
        return "，".join(f'{html.escape(d["label"])}{"↑" if d["contribution"] > 0 else "↓"}' for d in items[:3])

    return (f'<div class="card"><div class="bank-head"><div><div class="bank-name">{html.escape(BANK_NAMES[t])}</div>'
            f'<div class="bank-px">{t} · 收盘 {r["close"]:.2f}</div></div>'
            f'<span class="badge {ACTION_CLASS.get(action, "neutral")}">{html.escape(action)}</span></div>'
            + _metric("低点概率", r["p_low"], r["p_low_pct"], res.thresholds["low"], bool(r["low_ok"]),
                      "--plow", "≥")
            + _metric("暴跌风险", r["p_crash"], r["p_crash_pct"], res.thresholds["crash"], bool(crash_ok),
                      "--pcrash", "<")
            + f'<div class="kv">{kv_html}</div>'
            f'<div class="drivers"><b>推高低点概率：</b>{drv([d for d in info["drivers_low"] if d["contribution"] > 0]) or "—"}<br>'
            f'<b>推高暴跌风险：</b>{drv([d for d in info["drivers_crash"] if d["contribution"] > 0]) or "—"}</div></div>')


def _recent_table(res, weeks=12):
    w = res.weekly
    dates = sorted(w["date"].unique())[-weeks:][::-1]
    head = "".join(f'<th>{html.escape(BANK_NAMES[t])}</th>' for t in TICKERS)
    rows = []
    for d in dates:
        cells = []
        for t in TICKERS:
            r = w[(w["date"] == d) & (w["ticker"] == t)].iloc[0]
            cells.append(f'<td><span class="badge {ACTION_CLASS.get(r["action"], "neutral")}">{html.escape(r["action"])}</span> '
                         f'<span class="sub">{r["p_low"]:.2f} / {r["p_crash"]:.2f}</span></td>')
        rows.append(f'<tr><td>{pd.Timestamp(d).date()}</td>{"".join(cells)}</tr>')
    return (f'<div class="tbl-wrap"><table><thead><tr><th>周</th>{head}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>'
            '<div class="sub" style="margin-top:6px">每格：规则状态，低点概率 / 暴跌风险</div>')


def _perf_table(res):
    tr = res.trades
    done = tr[~tr["open"]]
    periods = [("2008–2019", done["entry"] < "2020-01-01"), ("2020 至今", done["entry"] >= "2020-01-01"),
               ("全部", pd.Series(True, index=done.index))]
    rows = []
    for name, mask in periods:
        d = done[mask]
        rows.append(f'<tr><td>{name}</td><td class="num">{len(d)}</td>'
                    f'<td class="num {_cls(d["ret"].mean())}">{_fmt_pct(d["ret"].mean())}</td>'
                    f'<td class="num">{(d["ret"] > 0).mean() * 100:.0f}%</td>'
                    f'<td class="num neg">{_fmt_pct(d["ret"].min())}</td>'
                    f'<td class="num pos">{_fmt_pct(d["ret"].max())}</td>'
                    f'<td class="num neg">{_fmt_pct(d["mae"].min())}</td></tr>')
    summary = ('<div class="tbl-wrap"><table><thead><tr><th>时段</th><th class="num">已完成交易</th>'
               '<th class="num">单笔平均</th><th class="num">胜率</th><th class="num">最差</th>'
               '<th class="num">最好</th><th class="num">持仓中最大浮亏</th></tr></thead>'
               f'<tbody>{"".join(rows)}</tbody></table></div>')

    def trade_rows(df):
        out = []
        for x in df.sort_values("entry", ascending=False).itertuples():
            status = "未到期（按最新收盘）" if x.open else "已完成"
            out.append(f'<tr><td>{x.entry.date()}</td><td>{html.escape(BANK_NAMES[x.ticker])}</td>'
                       f'<td>{html.escape(x.path)}</td><td class="num">{x.entry_px:.2f}</td>'
                       f'<td>{x.exit.date()}</td><td class="num {_cls(x.ret)}">{_fmt_pct(x.ret)}</td>'
                       f'<td class="num neg">{_fmt_pct(x.mae)}</td><td>{status}</td></tr>')
        return "".join(out)

    head = ('<thead><tr><th>买入周</th><th>银行</th><th>路径</th><th class="num">买入价（复权）</th>'
            '<th>卖出周</th><th class="num">收益（含成本）</th><th class="num">最大浮亏</th><th>状态</th></tr></thead>')
    recent = tr[tr["entry"] >= "2020-01-01"]
    older = tr[tr["entry"] < "2020-01-01"]
    return (summary + '<h2>交易记录（2020 至今）</h2>'
            f'<div class="tbl-wrap"><table>{head}<tbody>{trade_rows(recent)}</tbody></table></div>'
            f'<details><summary>展开 2008–2019 年交易（{len(older)} 笔）</summary>'
            f'<div class="tbl-wrap"><table>{head}<tbody>{trade_rows(older)}</tbody></table></div></details>')


def build(res):
    figs = {t: _bank_figure(res, t) for t in TICKERS}
    tabs = "".join(f'<button class="tab" data-t="{t}">{html.escape(BANK_NAMES[t])}</button>' for t in TICKERS)
    charts = "".join(f'<div class="chart" id="chart-{t}"></div>' for t in TICKERS)
    thr = res.thresholds
    chips = [f"低点概率 ≥ {thr['low']:.3f}（2008–19 前10%）", f"暴跌风险 < {thr['crash']:.3f}（2008–19 中位数）",
             f"或：近{PANIC_LOOKBACK}周低点达标 + VIX 较4周高点回落 ≥{-VIX_RETREAT:.0%} + STI 40周均线向上",
             f"冷却 {COOLDOWN_WEEKS} 周 · 每家每年 ≤ {MAX_PER_YEAR} 次", f"回测持有 {HOLD_WEEKS} 周 · 成本 0.3%"]
    page = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>新加坡银行信号看板</title><style>{CSS}</style>
<script src="https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js"></script></head>
<body><div class="wrap">
<h1>新加坡银行股 · 周度买入信号</h1>
<div class="sub">数据截至 {res.as_of.date()}（周五收盘）· 规则 R4b + {COOLDOWN_WEEKS} 周冷却期</div>
<div class="chips">{"".join(f'<span class="chip">{html.escape(c)}</span>' for c in chips)}</div>
<h2>市场环境</h2><div class="grid g4">{_market_tiles(res)}</div>
<h2>本周状态</h2><div class="grid g3">{"".join(_bank_card(res, t) for t in TICKERS)}</div>
<h2>走势与概率</h2><div class="tabs" role="tablist">{tabs}</div>
<div class="card" style="padding:8px">{charts}</div>
<div class="sub" style="margin-top:6px">绿色三角为规则买入，浅绿色区域为 {HOLD_WEEKS} 周持有期，虚线为门槛。</div>
<h2>最近 12 周</h2>{_recent_table(res)}
<h2>规则回测表现</h2>{_perf_table(res)}
<div class="foot">
<b>说明</b><br>
· 低点概率：逻辑回归模型估计“本周处于 10% ZigZag 低点区”的概率，用 3 年滚动百分位特征，每年 1 月只用当时已知的数据重新训练。<br>
· 暴跌风险：逻辑回归模型估计“未来 {HOLD_WEEKS} 周内最低价较本周收盘再跌 ≥10%”的概率，用标准化后的原始特征；绝对数值偏高，主要用于排序。<br>
· 门槛按 2008–2019 年的模型分数固定；“恐慌回落路径”中的均线条件是参考 2020 年后数据加入的，2020 年后结果并非严格的样本外。<br>
· 历史百分位：与 2008 年以来、截至该周的全部模型分数比较。价格为股息复权价。<br>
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
