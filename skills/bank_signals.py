"""
Weekly buy signals for SG banks — rule R4b with a 13-week cooldown.

Signal (per bank-week), thresholds fixed on 2008-2019 walk-forward scores:
  main path : P(low) in top 10% AND P(crash) below median
  panic path: P(low) top 10% within the last 3 weeks AND VIX >= 15% off its
              4-week peak AND STI 40-week MA rising (8-week slope > 0)
  signal = main OR panic
Execution: buy on the first signal week, at most MAX_PER_YEAR buys per bank per
calendar year, COOLDOWN_WEEKS between buys. Backtest trades hold HOLD_WEEKS.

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
COOLDOWN_WEEKS = 13
MAX_PER_YEAR = 4
HOLD_WEEKS = 8
HISTORY_START = "2008-01-01"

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


def _action(row):
    if row["buy"]:
        return "买入"
    if row["holding"]:
        return "持有中"
    if row["exit_week"]:
        return "到期卖出"
    if row["signal"] and row["cooldown_active"]:
        return "有信号·冷却中"
    if row["signal"]:
        return "有信号·已达年度上限"
    if row["cooldown_active"]:
        return "冷却中"
    if row["low_ok"]:
        return "像低点·风险偏高"
    return "观望"


def compute():
    df = make_dataset("zone")
    cols = FEATURE_SETS["all"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df["p_low"], m_low = walk_forward(df, cols, "low")
        df["p_crash"], m_crash = crash_walk_forward(df, cols)

    fit = df[(df["date"] >= THRESHOLD_FIT[0]) & (df["date"] < THRESHOLD_FIT[1])
             & df["p_low"].notna() & df["p_crash"].notna()]
    thr_low, thr_crash = fit["p_low"].quantile(LOW_Q), fit["p_crash"].quantile(CRASH_Q)

    low_ok = _pivot(df, "p_low") >= thr_low
    main = low_ok & (_pivot(df, "p_crash") < thr_crash)
    panic = (low_ok.astype(int).rolling(PANIC_LOOKBACK, min_periods=1).max().astype(bool)
             & (_pivot(df, "vix_off_peak4") <= VIX_RETREAT)
             & (_pivot(df, "sti_ma40_slope8") > 0))
    main, panic = main.fillna(False), panic.fillna(False)
    signal = main | panic

    close, low = _pivot(df, "close"), _pivot(df, "low")
    start = pd.Timestamp(HISTORY_START)
    trades = []
    for t in TICKERS:
        _, tr = _run(close[t], low[t], signal[t], HOLD_WEEKS, start, None,
                     max_per_year=MAX_PER_YEAR, cooldown=COOLDOWN_WEEKS)
        for x in tr:
            path = "主路径" if main.at[x["entry"], t] else "恐慌回落路径"
            trades.append({"ticker": t, "entry": x["entry"], "exit": x["exit"],
                           "entry_px": close.at[x["entry"], t], "exit_px": close.at[x["exit"], t],
                           "ret": x["ret"], "mae": x["mae"], "open": x["open"], "path": path})
    trades = pd.DataFrame(trades).sort_values(["entry", "ticker"]).reset_index(drop=True)

    w = df[df["date"] >= start][["date", "ticker", "close", "p_low", "p_crash", "vix_lvl",
                                 "vix_off_peak4", "sti_dev_ma40", "sti_ma40_slope8"]].copy()
    ref = df[(df["date"] >= start) & df["p_low"].notna()]
    for c in ["p_low", "p_crash"]:
        w[f"{c}_pct"] = _expanding_pct(w[c].to_numpy(), w["date"].to_numpy(),
                                       ref[c].to_numpy(), ref["date"].to_numpy())
    for name, panel in [("low_ok", low_ok), ("main_path", main), ("panic_path", panic), ("signal", signal)]:
        w[name] = [bool(panel.at[d, t]) for d, t in zip(w["date"], w["ticker"])]

    cooldown = pd.Timedelta(weeks=COOLDOWN_WEEKS)
    buy, holding, exit_week, cool_active, cool_until = [], [], [], [], []
    by_bank = {t: trades[trades["ticker"] == t] for t in TICKERS}
    for d, t in zip(w["date"], w["ticker"]):
        tb = by_bank[t]
        buy.append(bool((tb["entry"] == d).any()))
        holding.append(bool(((tb["entry"] < d) & ((d < tb["exit"]) | (tb["open"] & (d <= tb["exit"])))).any()))
        exit_week.append(bool(((tb["exit"] == d) & ~tb["open"]).any()))
        past = tb.loc[tb["entry"] <= d, "entry"]
        until = past.max() + cooldown if len(past) else pd.NaT
        cool_until.append(until)
        cool_active.append(bool(len(past)) and d < until and not (tb["entry"] == d).any())
    w["buy"], w["holding"], w["exit_week"] = buy, holding, exit_week
    w["cooldown_active"], w["cooldown_until"] = cool_active, cool_until
    w["action"] = w.apply(_action, axis=1)

    last_year = max(m_low)
    latest = {}
    for t in TICKERS:
        i = df.index[df["ticker"] == t][-1]
        open_tr = trades[(trades["ticker"] == t) & trades["open"]]
        latest[t] = {
            "drivers_low": _drivers(df, i, cols, m_low[last_year]),
            "drivers_crash": _drivers(df, i, cols, m_crash[last_year]),
            "open_trade": open_tr.iloc[-1].to_dict() if len(open_tr) else None,
        }

    return SimpleNamespace(weekly=w.reset_index(drop=True), trades=trades,
                           thresholds={"low": thr_low, "crash": thr_crash}, latest=latest,
                           as_of=w["date"].max())


def save(res, db_path=DB_PATH):
    out = res.weekly.copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out["cooldown_until"] = out["cooldown_until"].dt.strftime("%Y-%m-%d")
    with sqlite3.connect(db_path) as conn:
        out.to_sql("weekly_signals", conn, if_exists="replace", index=False)


def summarize_latest(res):
    lines = [f"SG bank signals — week ending {res.as_of.date()}  "
             f"(P(low) >= {res.thresholds['low']:.3f}, P(crash) < {res.thresholds['crash']:.3f}, "
             f"cooldown {COOLDOWN_WEEKS}w)"]
    last = res.weekly[res.weekly["date"] == res.as_of]
    m = last.iloc[0]
    lines.append(f"  Market: VIX {m['vix_lvl']:.1f} ({m['vix_off_peak4'] * 100:+.1f}% vs 4w peak), "
                 f"STI vs 40w MA {m['sti_dev_ma40'] * 100:+.1f}%, MA slope {m['sti_ma40_slope8'] * 100:+.1f}%")
    for r in last.itertuples():
        cd = f", cooldown until {r.cooldown_until.date()}" if r.cooldown_active else ""
        lines.append(f"  {r.ticker} {r.close:7.2f}  P(low) {r.p_low:.2f} (pct {r.p_low_pct * 100:.0f})  "
                     f"P(crash) {r.p_crash:.2f} (pct {r.p_crash_pct * 100:.0f})  -> {r.action}{cd}")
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
