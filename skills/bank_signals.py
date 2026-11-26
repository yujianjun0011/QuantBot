"""
Weekly buy signals for SG banks — two rule versions with a 13-week cooldown.

Conditions (per bank-week), thresholds fixed on 2008-2019 walk-forward scores:
  main path : P(low) in top 10% AND P(crash) below median
  panic path: P(low) top 10% within the last 3 weeks AND VIX >= 15% below its
              20-trading-day peak AND STI 40-week MA rising (8-week slope > 0)
  reversal  : weekly close in the upper half of the week's range OR lower
              shadow >= 40% of the range (hammer)
Rules:
  aggressive (进取版) = main OR panic
  steady     (稳健版) = aggressive AND reversal          <- primary
Execution: buy on the first signal week, at most MAX_PER_YEAR buys per bank per
calendar year, COOLDOWN_WEEKS between buys. Backtest trades hold HOLD_WEEKS.
Optional add (补仓): one more tranche inside the cooldown when the close is below the
first entry and P(low) is still top 10%; sold together with the first tranche.
US data (VIX, 10Y) use the previous US close, the last one known at the SGX close.

Run:
    py -m skills.bank_signals   -> prints this week's status, writes table weekly_signals
"""
import sqlite3
import sys
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd

from skills.pivot_model import FEATURE_SETS, TICKERS, _model_space, crash_walk_forward, make_dataset, walk_forward
from skills.signal_backtest import _run
from skills.zigzag import DB_PATH

THRESHOLD_FIT = ("2008-01-01", "2020-01-01")
LOW_Q, CRASH_Q = 0.9, 0.5
VIX_RETREAT = -0.15
PANIC_LOOKBACK = 3
CLOSE_LOC_MIN, LOWER_SHADOW_MIN = 0.5, 0.4
COOLDOWN_WEEKS = 13
MAX_PER_YEAR = 4
HOLD_WEEKS = 8
HISTORY_START = "2008-01-01"
COST = 0.003

# Exit schemes for the added tranche, driven by P(high) (thresholds = 2008-2019 quantiles).
EXIT_A_MIN, EXIT_A_MAX, EXIT_A_Q = 8, 26, 0.9   # hold >= 8w, then exit once P(high) in top 10%, cap 26w
EXIT_B_MAX, EXIT_B_Q = 13, 0.8                  # exit once P(high) in top 20%, cap 13w
EXITS = {
    "fixed": {"name": "固定8周", "desc": f"持有 {HOLD_WEEKS} 周卖出"},
    "A": {"name": "A 延长持有", "desc": f"至少持有 {EXIT_A_MIN} 周，之后高点概率进入前10%即卖出，最长 {EXIT_A_MAX} 周"},
    "B": {"name": "B 提前离场", "desc": f"高点概率进入前20%即卖出，最长 {EXIT_B_MAX} 周"},
}

# Optional second tranche ("补仓"): within the cooldown after a buy, the first week whose close is
# below the first tranche's entry and P(low) is still in the top 10%. At most one; it is sold
# together with the first tranche under whichever exit scheme is followed.
ADD_WINDOW = COOLDOWN_WEEKS
ADD_DESC = f"买入后 {ADD_WINDOW} 周冷却期内，收盘低于第一笔买入价且低点概率仍在前10%，补一笔（最多1笔），与第一笔同时卖出"

RULES = {
    "steady": {"name": "稳健版", "desc": "主路径或恐慌回落路径，且本周出现周内反转"},
    "aggressive": {"name": "进取版", "desc": "主路径或恐慌回落路径"},
}
PRIMARY = "steady"

BANK_NAMES = {"D05.SI": "DBS 星展", "O39.SI": "OCBC 华侨", "U11.SI": "UOB 大华"}
FEATURE_LABELS = {
    "rsi14": "RSI(14)", "dev_ma40": "偏离40周均线", "roc4": "4周涨跌", "roc13": "13周涨跌",
    "dd_52w": "距52周高点回撤", "rise_52w": "距52周低点涨幅", "hv20d": "20日波动率",
    "atr_ratio": "ATR比率", "vol_ratio": "成交量比", "macd_hist": "MACD柱", "bb_pos": "布林带位置",
    "rs_sti13": "相对STI强弱", "bull_div": "底背离", "bear_div": "顶背离", "vol_climax4": "近4周放量",
    "leg_move_rel": "波段位置", "leg_weeks": "波段周数", "sti_dev_ma40": "STI偏离40周均线",
    "sti_dd_52w": "STI距52周高点", "vix_lvl": "VIX水平", "vix_chg4": "VIX 4周变化",
    "tnx_chg13": "美债收益率13周变化",
}


def _pivot(df, col):
    return df.pivot(index="date", columns="ticker", values=col)[TICKERS]


def _expanding_pct(values, dates, ref_values, ref_dates):
    """Share of reference scores dated on/before each row that are below the row's score."""
    order = np.argsort(ref_dates)
    rd, rv = ref_dates[order], ref_values[order]
    out = np.full(len(values), np.nan)
    for k, (v, d) in enumerate(zip(values, dates)):
        if np.isnan(v):
            continue
        hist = rv[: np.searchsorted(rd, d, side="right")]
        hist = hist[~np.isnan(hist)]
        out[k] = (hist < v).mean() if len(hist) else np.nan
    return out


def _drivers(df, i, cols, model, n=4):
    X, neutral = _model_space(df.loc[[i]], cols, model)
    x = X[0].astype(float)
    contrib = model.coef_[0] * (x - neutral)
    order = np.argsort(-np.abs(contrib))[:n]
    return [{"feature": cols[j], "label": FEATURE_LABELS.get(cols[j], cols[j]),
             "value": float(df.at[i, cols[j]]), "contribution": float(contrib[j])} for j in order]


def _simulate(signal, close, low, main):
    trades = []
    for t in TICKERS:
        _, tr = _run(close[t], low[t], signal[t], HOLD_WEEKS, pd.Timestamp(HISTORY_START), None,
                     max_per_year=MAX_PER_YEAR, cooldown=COOLDOWN_WEEKS)
        for x in tr:
            trades.append({"ticker": t, "entry": x["entry"], "exit": x["exit"],
                           "entry_px": close.at[x["entry"], t], "exit_px": close.at[x["exit"], t],
                           "ret": x["ret"], "mae": x["mae"], "open": x["open"],
                           "path": "主路径" if main.at[x["entry"], t] else "恐慌回落路径"})
    cols = ["ticker", "entry", "exit", "entry_px", "exit_px", "ret", "mae", "open", "path"]
    return pd.DataFrame(trades, columns=cols).sort_values(["entry", "ticker"]).reset_index(drop=True)


def _exit_offset(phs, avail, scheme, thresholds):
    """Weeks after entry at which the tranche is sold; None if not yet decided (still open)."""
    if scheme == "fixed":
        return HOLD_WEEKS if avail >= HOLD_WEEKS else None
    if scheme == "A":
        for k in range(EXIT_A_MIN, min(EXIT_A_MAX, avail) + 1):
            if phs[k] >= thresholds["high_A"]:
                return k
        return EXIT_A_MAX if avail >= EXIT_A_MAX else None
    for k in range(1, min(EXIT_B_MAX, avail) + 1):
        if phs[k] >= thresholds["high_B"]:
            return k
    return EXIT_B_MAX if avail >= EXIT_B_MAX else None


def _apply_exits(trades, close, p_high, thresholds):
    """Add exit date / return / weeks / open flag for every exit scheme to each trade."""
    trades = trades.copy()
    for s in EXITS:
        exits, rets, weeks, opens = [], [], [], []
        for x in trades.itertuples():
            px, ph = close[x.ticker], p_high[x.ticker].fillna(0).to_numpy()
            i = px.index.get_loc(x.entry)
            avail = len(px) - 1 - i
            k = _exit_offset(ph[i:], avail, s, thresholds)
            j = i + (k if k is not None else avail)
            exits.append(px.index[j])
            rets.append(px.iloc[j] / px.iloc[i] * (1 - COST) - 1)
            weeks.append(j - i)
            opens.append(k is None)
        trades[f"exit_{s}"], trades[f"ret_{s}"] = exits, rets
        trades[f"weeks_{s}"], trades[f"open_{s}"] = weeks, opens
    return trades


def _apply_adds(trades, close, low_ok):
    """Add the optional second tranche: add_date / add_px / add_until, and per exit scheme
    add_ret_{s} (NaN if no add before that scheme's exit) and pos_ret_{s} (per-unit position return)."""
    trades = trades.copy()
    cols = {k: [] for k in ["add_date", "add_px", "add_until"]}
    per_s = {f"{p}_{s}": [] for s in EXITS for p in ("add_ret", "pos_ret")}
    for x in trades.itertuples():
        px, ok = close[x.ticker], low_ok[x.ticker]
        i = px.index.get_loc(x.entry)
        last = i + ADD_WINDOW - 1
        k_add = next((k for k in range(i + 1, min(last, len(px) - 1) + 1)
                      if ok.iloc[k] and px.iloc[k] < x.entry_px), None)
        cols["add_until"].append(px.index[last] if last < len(px) else x.entry + pd.Timedelta(weeks=ADD_WINDOW - 1))
        cols["add_date"].append(px.index[k_add] if k_add is not None else pd.NaT)
        cols["add_px"].append(px.iloc[k_add] if k_add is not None else np.nan)
        for s in EXITS:
            j = px.index.get_loc(getattr(x, f"exit_{s}"))
            r1 = getattr(x, f"ret_{s}")
            valid = k_add is not None and (k_add < j or (getattr(x, f"open_{s}") and k_add <= j))
            r2 = px.iloc[j] / px.iloc[k_add] * (1 - COST) - 1 if valid else np.nan
            per_s[f"add_ret_{s}"].append(r2)
            per_s[f"pos_ret_{s}"].append((r1 + r2) / 2 if valid else r1)
    for k, v in {**cols, **per_s}.items():
        trades[k] = v
    return trades


def _status(w, trades, signal_col, prefix):
    cooldown = pd.Timedelta(weeks=COOLDOWN_WEEKS)
    by_bank = {t: trades[trades["ticker"] == t] for t in TICKERS}
    cols = {k: [] for k in ["buy", "add", "holding", "exit_week", "cooldown_active", "cooldown_until"]}
    held = lambda tb, d: np.column_stack([(tb["entry"] < d) & ((d < tb[f"exit_{s}"]) | tb[f"open_{s}"])
                                          for s in EXITS]).any(axis=1)
    for d, t in zip(w["date"], w["ticker"]):
        tb = by_bank[t]
        is_buy = bool((tb["entry"] == d).any())
        cols["buy"].append(is_buy)
        cols["add"].append(bool(((tb["add_date"] == d) & held(tb, d)).any()) if len(tb) else False)
        cols["holding"].append(bool(((tb["entry"] < d) & ((d < tb["exit"]) | (tb["open"] & (d <= tb["exit"])))).any()))
        cols["exit_week"].append(bool(((tb["exit"] == d) & ~tb["open"]).any()))
        past = tb.loc[tb["entry"] <= d, "entry"]
        until = past.max() + cooldown if len(past) else pd.NaT
        cols["cooldown_until"].append(until)
        cols["cooldown_active"].append(bool(len(past)) and d < until and not is_buy)
    for k, v in cols.items():
        w[f"{prefix}_{k}"] = v

    def action(r):
        if r[f"{prefix}_buy"]:
            return "买入"
        if r[f"{prefix}_add"]:
            return "可补仓"
        if r[f"{prefix}_holding"]:
            return "持有中"
        if r[f"{prefix}_exit_week"]:
            return "到期卖出"
        if r[signal_col] and r[f"{prefix}_cooldown_active"]:
            return "有信号·冷却中"
        if r[signal_col]:
            return "有信号·已达年度上限"
        if r[f"{prefix}_cooldown_active"]:
            return "冷却中"
        if r["low_ok"]:
            return "像低点·条件未齐"
        return "观望"

    w[f"{prefix}_action"] = w.apply(action, axis=1)


def verdict(r, thresholds):
    """One-sentence signal-only verdict (ignores cooldown and positions)."""
    pl, pc = r["p_low"], r["p_crash"]
    low_txt = f"低点概率 {pl:.2f}（历史第 {r['p_low_pct'] * 100:.0f} 百分位）"
    crash_ok = pc < thresholds["crash"]
    crash_txt = (f"暴跌风险 {pc:.2f}{'低于' if crash_ok else '高于'}门槛 {thresholds['crash']:.3f}"
                 f"（第 {r['p_crash_pct'] * 100:.0f} 百分位）")
    vix_peak = r["vix_lvl"] / (1 + r["vix_off_peak20d"])
    vix_ok = r["vix_off_peak20d"] <= VIX_RETREAT
    vix_txt = (f"VIX {r['vix_lvl']:.1f} 较20日高点 {vix_peak:.1f} 回落 {-r['vix_off_peak20d'] * 100:.0f}%"
               if r["vix_off_peak20d"] < 0 else f"VIX {r['vix_lvl']:.1f} 处于20日高点")
    rev_txt = f"本周收盘位于周内区间 {r['close_loc'] * 100:.0f}% 处、下影线占 {r['lower_shadow'] * 100:.0f}%"
    bull = r["sti_ma40_slope8"] > 0
    if r["main_path"]:
        path_txt = f"{low_txt}，{crash_txt}，满足主路径"
    else:
        path_txt = (f"近 {PANIC_LOOKBACK} 周内低点概率曾进入前 10%（本周 {pl:.2f}），{vix_txt}，"
                    f"STI 40周均线向上，满足恐慌回落路径")

    if r["signal_steady"]:
        return f"信号完整：{path_txt}；且{rev_txt}，出现周内反转——满足稳健版和进取版买入条件。"
    if r["signal_aggressive"]:
        return (f"满足进取版买入条件：{path_txt}；但{rev_txt}，尚未出现周内反转，"
                f"稳健版需等待收盘回到周内区间上半部或出现长下影线。")
    if r["low_ok"] or r["low_recent"]:
        missing = []
        if not crash_ok:
            missing.append(crash_txt)
        if not vix_ok:
            missing.append(f"{vix_txt}，未达 15%（需降至约 {vix_peak * 0.85:.1f} 以下）")
        if not bull:
            missing.append("STI 40周均线向下，恐慌回落路径不适用")
        head = low_txt + "，像阶段性低点" if r["low_ok"] else f"近 {PANIC_LOOKBACK} 周内低点概率曾达标"
        return (f"{head}；但{'；'.join(missing)}，两条买入路径都未满足。"
                f"{'' if r['reversal'] else '另外' + rev_txt + '，也未出现周内反转。'}")
    return f"不像阶段性低点：{low_txt}，低于门槛 {thresholds['low']:.3f}，无买入信号。"


def _names(rows):
    return "、".join(BANK_NAMES[t].split()[0] for t in rows["ticker"])


def sector_verdict(last, thresholds):
    """Number-free, signal-only conclusion across the three banks for one week."""
    steady, aggr = last[last["signal_steady"]], last[last["signal_aggressive"] & ~last["signal_steady"]]
    near = last[(last["low_ok"] | last["low_recent"]) & ~last["signal_aggressive"]]
    m = last.iloc[0]
    vix_calm = m["vix_off_peak20d"] <= VIX_RETREAT
    bull = m["sti_ma40_slope8"] > 0

    if len(steady) >= 2:
        return (f"{_names(steady)}已出现完整买入信号（像阶段性低点、买入条件满足并出现周内反转），"
                "板块整体处于较好的买入窗口。")
    if len(steady) == 1:
        rest = "其余两家条件未齐" if len(aggr) == 0 else f"{_names(aggr)}仅满足进取版条件、仍待反转确认"
        return f"{_names(steady)}出现完整买入信号，{rest}；以个股机会为主，板块信号尚未全面确认。"
    if len(aggr):
        return (f"{_names(aggr)}已满足进取版条件，但尚未出现周内反转；稳健做法是等待价格企稳确认后再介入。")
    if len(near):
        reasons = []
        risky = near["p_crash"] >= thresholds["crash"]
        if risky.all():
            reasons.append("短期暴跌风险偏高")
        elif risky.any():
            reasons.append(f"{_names(near[risky])}短期暴跌风险偏高")
        if not vix_calm:
            reasons.append("市场恐慌尚未消退")
        if not bull:
            reasons.append("大盘中期趋势向下")
        if not near["reversal"].any():
            reasons.append("价格还没有出现止跌反转")
        scope = "三家银行都" if len(near) == len(last) else f"{_names(near)}"
        why = "，但" + "、".join(reasons) if reasons else "，但买入条件尚未齐备"
        return f"{scope}处在像阶段性低点的位置{why}，暂不具备买入条件；宜继续等待风险回落和价格企稳。"
    return "三家银行都不处于阶段性低点区域，没有买入信号，继续观望。"


def compute():
    df = make_dataset("zone")
    cols = FEATURE_SETS["all"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df["p_low"], m_low = walk_forward(df, cols, "low")
        df["p_high"], m_high = walk_forward(df, cols, "high")
        df["p_crash"], m_crash = crash_walk_forward(df, cols)

    fit = df[(df["date"] >= THRESHOLD_FIT[0]) & (df["date"] < THRESHOLD_FIT[1])
             & df["p_low"].notna() & df["p_crash"].notna()]
    thresholds = {"low": fit["p_low"].quantile(LOW_Q), "crash": fit["p_crash"].quantile(CRASH_Q),
                  "high_A": fit["p_high"].quantile(EXIT_A_Q), "high_B": fit["p_high"].quantile(EXIT_B_Q)}

    low_ok = (_pivot(df, "p_low") >= thresholds["low"]).fillna(False)
    low_recent = low_ok.astype(int).rolling(PANIC_LOOKBACK, min_periods=1).max().astype(bool)
    main = (low_ok & (_pivot(df, "p_crash") < thresholds["crash"])).fillna(False)
    panic = (low_recent & (_pivot(df, "vix_off_peak20d") <= VIX_RETREAT)
             & (_pivot(df, "sti_ma40_slope8") > 0)).fillna(False)
    reversal = ((_pivot(df, "close_loc") >= CLOSE_LOC_MIN)
                | (_pivot(df, "lower_shadow") >= LOWER_SHADOW_MIN)).fillna(False)
    signals = {"aggressive": main | panic}
    signals["steady"] = signals["aggressive"] & reversal

    close, low, p_high = _pivot(df, "close"), _pivot(df, "low"), _pivot(df, "p_high")
    trades = {k: _apply_adds(_apply_exits(_simulate(s, close, low, main), close, p_high, thresholds), close, low_ok)
              for k, s in signals.items()}

    start = pd.Timestamp(HISTORY_START)
    w = df[df["date"] >= start][["date", "ticker", "close", "p_low", "p_high", "p_crash", "vix_lvl",
                                 "vix_off_peak20d", "sti_dev_ma40", "sti_ma40_slope8", "close_loc",
                                 "lower_shadow"]].copy()
    ref = df[(df["date"] >= start) & df["p_low"].notna()]
    for c in ["p_low", "p_high", "p_crash"]:
        w[f"{c}_pct"] = _expanding_pct(w[c].to_numpy(), w["date"].to_numpy(),
                                       ref[c].to_numpy(), ref["date"].to_numpy())
    panels = {"low_ok": low_ok, "low_recent": low_recent, "main_path": main, "panic_path": panic,
              "reversal": reversal, "signal_aggressive": signals["aggressive"], "signal_steady": signals["steady"]}
    for name, panel in panels.items():
        w[name] = [bool(panel.at[d, t]) for d, t in zip(w["date"], w["ticker"])]
    w["high_A"] = w["p_high"] >= thresholds["high_A"]
    w["high_B"] = w["p_high"] >= thresholds["high_B"]
    w = w.reset_index(drop=True)
    for k in RULES:
        _status(w, trades[k], f"signal_{k}", k)
    w["verdict"] = [verdict(r, thresholds) for _, r in w.iterrows()]

    last_year = max(m_low)
    latest = {}
    for t in TICKERS:
        i = df.index[df["ticker"] == t][-1]
        latest[t] = {
            "drivers_low": _drivers(df, i, cols, m_low[last_year]),
            "drivers_crash": _drivers(df, i, cols, m_crash[last_year]),
            "open_trade": {k: (tr[(tr["ticker"] == t) & tr["open"]].iloc[-1].to_dict()
                               if ((tr["ticker"] == t) & tr["open"]).any() else None)
                           for k, tr in trades.items()},
            "open_tranches": {k: tr[(tr["ticker"] == t) & tr[[f"open_{s}" for s in EXITS]].any(axis=1)]
                              .to_dict("records") for k, tr in trades.items()},
        }
    return SimpleNamespace(weekly=w, trades=trades, thresholds=thresholds, latest=latest, as_of=w["date"].max())


def save(res, db_path=DB_PATH):
    out = res.weekly.copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].dt.strftime("%Y-%m-%d")
    with sqlite3.connect(db_path) as conn:
        out.to_sql("weekly_signals", conn, if_exists="replace", index=False)


def summarize_latest(res):
    lines = [f"SG bank signals — week ending {res.as_of.date()}  "
             f"(P(low) >= {res.thresholds['low']:.3f}, P(crash) < {res.thresholds['crash']:.3f}, "
             f"cooldown {COOLDOWN_WEEKS}w)"]
    last = res.weekly[res.weekly["date"] == res.as_of]
    m = last.iloc[0]
    lines.append(f"  Sector: {sector_verdict(last, res.thresholds)}")
    lines.append(f"  Market: VIX {m['vix_lvl']:.1f} ({m['vix_off_peak20d'] * 100:+.1f}% vs 20d peak), "
                 f"STI vs 40w MA {m['sti_dev_ma40'] * 100:+.1f}%, MA slope {m['sti_ma40_slope8'] * 100:+.1f}%")
    for _, r in last.iterrows():
        lines.append(f"  {r['ticker']} {r['close']:7.2f}  P(low) {r['p_low']:.2f}  P(crash) {r['p_crash']:.2f}  "
                     + "  ".join(f"{RULES[k]['name']}: {r[f'{k}_action']}" for k in RULES))
        lines.append(f"      {r['verdict']}")
    return "\n".join(lines)


def utf8_stdout():
    # Windows consoles default to cp1252, which cannot print the Chinese status labels.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")


def main():
    utf8_stdout()
    res = compute()
    save(res)
    print(summarize_latest(res))


if __name__ == "__main__":
    main()
