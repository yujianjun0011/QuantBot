"""
Entry-rule backtest for the SG-bank pivot signal.

Base signal per bank-week: P(low) >= LOW_THR and P(crash) < CRASH_THR, with
thresholds fixed on 2008-2019 walk-forward scores. Entry rules add
confirmation (persistence, breadth, price) on top. Exits are a fixed holding
period only, to measure returns — not a designed exit rule.

Trades enter at the signal week's (dividend-adjusted) close, hold H weeks,
pay COST round trip, and never stack on an open position. Per-bank rules run
three equal capital sleeves; sector rules put all capital in an equal-weight
basket of the three banks.

Run:
    py -m skills.signal_backtest
"""
import warnings

import numpy as np
import pandas as pd

from skills.pivot_model import FEATURE_SETS, TICKERS, crash_walk_forward, make_dataset, walk_forward

THRESHOLD_FIT_END = "2020-01-01"
HOLDS = [8, 13]
COST = 0.003
PERIODS = {"2020-2026 (OOS)": ("2020-01-01", None), "2008-2019": ("2008-01-01", "2020-01-01")}


def load_panel():
    df = make_dataset("zone")
    cols = FEATURE_SETS["all"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p_low, _ = walk_forward(df, cols, "low")
        p_crash, _ = crash_walk_forward(df, cols)
    df = df.assign(p_low=p_low, p_crash=p_crash)
    fit = df[(df["date"] < THRESHOLD_FIT_END) & df["p_low"].notna() & df["p_crash"].notna()]
    low_thr, crash_thr = fit["p_low"].quantile(0.9), fit["p_crash"].quantile(0.5)
    df["sig"] = (df["p_low"] >= low_thr) & (df["p_crash"] < crash_thr)
    df["score"] = df["p_low"] * (1 - df["p_crash"])
    panel = {c: df.pivot(index="date", columns="ticker", values=c)[TICKERS]
             for c in ["close", "low", "p_low", "p_crash", "score"]}
    panel["sig"] = df.pivot(index="date", columns="ticker", values="sig")[TICKERS].fillna(False).astype(bool)
    panel["thresholds"] = (low_thr, crash_thr)
    panel["fit"] = fit
    return panel


def entry_rules(close, sig):
    s = sig.astype(int)
    up = close > close.shift(1)
    recent = s.rolling(3, min_periods=1).max().astype(bool)
    per_bank = {
        "1 any signal": sig,
        "2 two weeks in a row": sig & sig.shift(1, fill_value=False),
        "3 three weeks in a row": sig & sig.shift(1, fill_value=False) & sig.shift(2, fill_value=False),
        "4 >=2 signals in 4w": s.rolling(4, min_periods=1).sum() >= 2,
        "5 signal in 3w + up close": recent & up,
    }
    n_now = s.sum(axis=1)
    n_4w = s.rolling(4, min_periods=1).max().sum(axis=1)
    sector = {
        "6 basket: any bank": n_now >= 1,
        "7 basket: >=2 banks same week": n_now >= 2,
        "8 basket: all 3 banks same week": n_now >= 3,
        "9 basket: >=2 banks within 4w": n_4w >= 2,
    }
    return per_bank, sector


def _run(price, low, entries, hold, start, end, max_per_year=None, cooldown=0):
    """Single-asset sleeve: returns weekly equity series and trade list.

    max_per_year caps entries per calendar year; cooldown is the minimum number
    of weeks between two entries.
    """
    idx = price.index[(price.index >= start) & ((end is None) | (price.index < (end or price.index[-1])))]
    if end is None:
        idx = price.index[price.index >= start]
    eq = pd.Series(1.0, index=idx)
    trades = []
    value, i = 1.0, 0
    pos = price.index.get_indexer(idx)
    last_entry = -10**9
    per_year = {}
    while i < len(idx):
        p = pos[i]
        year = price.index[p].year
        allowed = (p - last_entry >= cooldown
                   and (max_per_year is None or per_year.get(year, 0) < max_per_year))
        if allowed and entries.iloc[p] and not np.isnan(price.iloc[p]):
            last_entry = p
            per_year[year] = per_year.get(year, 0) + 1
            exit_p = min(p + hold, pos[-1])
            entry_px = price.iloc[p]
            path = price.iloc[p:exit_p + 1] / entry_px
            mae = (low.iloc[p + 1:exit_p + 1] / entry_px - 1).min() if exit_p > p else 0.0
            eq.iloc[i] = value
            for k, v in enumerate(path.iloc[1:], start=1):
                eq.iloc[i + k] = value * v
            ret = path.iloc[-1] * (1 - COST) - 1
            value *= 1 + ret
            eq.iloc[i + len(path) - 1] = value
            trades.append({"entry": price.index[p], "exit": price.index[exit_p], "ret": ret,
                           "mae": mae, "open": exit_p - p < hold})
            i += len(path) - 1
            i += 1
            continue
        eq.iloc[i] = value
        i += 1
    return eq, trades


def _max_dd(eq):
    return (eq / eq.cummax() - 1).min()


def summarize(eq, trades, years, exposure):
    t = pd.DataFrame(trades)
    done = t[~t["open"]] if len(t) else t
    total = eq.iloc[-1] / eq.iloc[0] - 1
    return {
        "trades": len(t),
        "open": int(t["open"].sum()) if len(t) else 0,
        "avg%": done["ret"].mean() * 100 if len(done) else np.nan,
        "min%": done["ret"].min() * 100 if len(done) else np.nan,
        "max%": done["ret"].max() * 100 if len(done) else np.nan,
        "win%": (done["ret"] > 0).mean() * 100 if len(done) else np.nan,
        "worst intra-hold%": t["mae"].min() * 100 if len(t) else np.nan,
        "total%": total * 100,
        "CAGR%": ((1 + total) ** (1 / years) - 1) * 100,
        "maxDD%": _max_dd(eq) * 100,
        "exposure%": exposure * 100,
    }


def backtest(close, low, sig, start, end, hold):
    per_bank, sector = entry_rules(close, sig)
    window = (close.index >= start) & ((close.index < end) if end else True)
    years = (close.index[window][-1] - close.index[window][0]).days / 365.25
    basket = (close / close.loc[close.index[window][0]]).mean(axis=1)
    basket_low = (low / close.loc[close.index[window][0]]).mean(axis=1)

    rows, trade_log = {}, {}
    for name, ent in per_bank.items():
        eqs, trades, invested = [], [], 0
        for t in TICKERS:
            eq, tr = _run(close[t], low[t], ent[t], hold, start, end)
            eqs.append(eq)
            trades += [dict(x, ticker=t) for x in tr]
            invested += sum(1 for d in eq.index if any(x["entry"] < d <= x["exit"] for x in tr))
        eq = sum(eqs) / len(eqs)
        rows[name] = summarize(eq, trades, years, invested / (len(eq) * len(TICKERS)))
        trade_log[name] = trades
    for name, ent in sector.items():
        eq, tr = _run(basket, basket_low, ent, hold, start, end)
        invested = sum(1 for d in eq.index if any(x["entry"] < d <= x["exit"] for x in tr))
        rows[name] = summarize(eq, [dict(x, ticker="basket") for x in tr], years, invested / len(eq))
        trade_log[name] = [dict(x, ticker="basket") for x in tr]

    bh = basket[window] / basket[window].iloc[0]
    rows["buy & hold basket"] = {
        "total%": (bh.iloc[-1] - 1) * 100, "CAGR%": (bh.iloc[-1] ** (1 / years) - 1) * 100,
        "maxDD%": _max_dd(bh) * 100, "exposure%": 100.0,
    }
    return pd.DataFrame(rows).T, trade_log


def main():
    pd.set_option("display.width", 250)
    pn = load_panel()
    close, low, sig, (lt, ct) = pn["close"], pn["low"], pn["sig"], pn["thresholds"]
    print(f"Base signal: P(low) >= {lt:.3f} and P(crash) < {ct:.3f}; cost {COST:.1%} round trip; "
          f"data to {close.index[-1].date()}")
    for label, (start, end) in PERIODS.items():
        for hold in HOLDS:
            table, log = backtest(close, low, sig, pd.Timestamp(start), pd.Timestamp(end) if end else None, hold)
            print(f"\n=== {label}, hold {hold} weeks ===")
            print(table.round(1).to_string())
            if label.startswith("2020") and hold == 8:
                for name in ["1 any signal", "2 two weeks in a row", "7 basket: >=2 banks same week",
                             "9 basket: >=2 banks within 4w"]:
                    print(f"\n  trades: {name}")
                    for x in log[name]:
                        print(f"    {x['ticker']:7} {x['entry'].date()} -> {x['exit'].date()} "
                              f"{x['ret'] * 100:+6.1f}%  worst {x['mae'] * 100:+6.1f}%"
                              f"{'  (open, marked to market)' if x['open'] else ''}")


BUDGETS = [2, 3, 4]
BUDGET_HOLD = 8
NEAR_LOW_WEEKS = 2


def budget_filters(close, sig, score):
    dd26 = close / close.rolling(26, min_periods=1).max() - 1
    score_high = score >= score.rolling(26, min_periods=1).max()
    return {
        "A signal": sig,
        "B signal + score 26w high": sig & score_high,
        "C signal + dd26 >= 10%": sig & (dd26 <= -0.10),
        "D signal + dd26 >= 15%": sig & (dd26 <= -0.15),
        "E signal + 26w high + dd26 >= 10%": sig & score_high & (dd26 <= -0.10),
    }


def confirmed_lows(index):
    """Confirmed 10% ZigZag low dates per bank (first boundary pivot dropped)."""
    from skills.zigzag import load_weekly, zigzag
    out = {}
    for t in TICKERS:
        p = zigzag(load_weekly(t), 0.10)
        p = p[p["confirmed"]].iloc[1:]
        out[t] = pd.DatetimeIndex(p.loc[p["type"] == "low", "date"])
    return out


def _capture(trades_by_bank, lows, start, end):
    near = pd.Timedelta(weeks=NEAR_LOW_WEEKS)
    n_lows = caught = n_entries = entries_near = 0
    for t, trades in trades_by_bank.items():
        entries = pd.DatetimeIndex([x["entry"] for x in trades])
        lw = lows[t][(lows[t] >= start) & ((lows[t] < end) if end is not None else True)]
        n_lows += len(lw)
        caught += sum(((entries >= d - near) & (entries <= d + near)).any() for d in lw)
        n_entries += len(entries)
        entries_near += sum(((lows[t] >= e - near) & (lows[t] <= e + near)).any() for e in entries)
    return caught, n_lows, entries_near, n_entries


def budget_study(close, low, sig, score, start, end):
    window = (close.index >= start) & ((close.index < end) if end is not None else True)
    years = (close.index[window][-1] - close.index[window][0]).days / 365.25
    lows = confirmed_lows(close.index)
    rows = {}
    runs = [("no budget", None, 0)] + [(f"{n}/yr", n, int(round(52 / n))) for n in BUDGETS]
    for fname, ent in budget_filters(close, sig, score).items():
        for blabel, cap, cool in runs:
            if fname != "A signal" and cap is None:
                continue
            eqs, by_bank, invested = [], {}, 0
            for t in TICKERS:
                eq, tr = _run(close[t], low[t], ent[t], BUDGET_HOLD, start, end,
                              max_per_year=cap, cooldown=cool)
                eqs.append(eq)
                by_bank[t] = tr
                invested += sum(1 for d in eq.index if any(x["entry"] < d <= x["exit"] for x in tr))
            eq = sum(eqs) / len(eqs)
            trades = [dict(x, ticker=t) for t, tr in by_bank.items() for x in tr]
            r = summarize(eq, trades, years, invested / (len(eq) * len(TICKERS)))
            caught, n_lows, near, n_ent = _capture(by_bank, lows, start, end)
            r["buys/bank/yr"] = n_ent / len(TICKERS) / years
            r["lows caught"] = f"{caught}/{n_lows}"
            r["buys near low%"] = near / n_ent * 100 if n_ent else np.nan
            rows[f"{fname} | {blabel}"] = r
    return pd.DataFrame(rows).T


BUDGET_COLS = ["trades", "open", "buys/bank/yr", "avg%", "min%", "max%", "win%", "worst intra-hold%",
               "total%", "CAGR%", "maxDD%", "lows caught", "buys near low%"]
STUDY_PERIODS = [("2008-2019", ("2008-01-01", "2020-01-01")), ("2020-2026 (OOS)", ("2020-01-01", None))]


def main_budget():
    pd.set_option("display.width", 260)
    pn = load_panel()
    close, low, sig, score, (lt, ct) = pn["close"], pn["low"], pn["sig"], pn["score"], pn["thresholds"]
    print(f"Base signal: P(low) >= {lt:.3f} and P(crash) < {ct:.3f}; hold {BUDGET_HOLD}w; "
          f"cooldown = 52/N weeks; near-low = within {NEAR_LOW_WEEKS}w of a confirmed 10% ZigZag low")
    for label, (start, end) in STUDY_PERIODS:
        t = budget_study(close, low, sig, score, pd.Timestamp(start), pd.Timestamp(end) if end else None)
        print(f"\n=== {label} ===")
        print(t[BUDGET_COLS].to_string(float_format=lambda v: f"{v:.1f}"))


def relaxed_signals(pn):
    """Base signals with looser P(low) / P(crash) cut-offs, quantiles fixed on 2008-2019."""
    fit = pn["fit"]
    specs = {"low top10% & crash<p50": (0.90, 0.50), "low top20% & crash<p50": (0.80, 0.50),
             "low top30% & crash<p50": (0.70, 0.50), "low top30% & crash<p70": (0.70, 0.70)}
    out = {}
    for name, (ql, qc) in specs.items():
        lt, ct = fit["p_low"].quantile(ql), fit["p_crash"].quantile(qc)
        out[name] = ((pn["p_low"] >= lt) & (pn["p_crash"] < ct)).fillna(False), (lt, ct)
    return out


def relaxed_study(pn, start, end):
    close, low, score = pn["close"], pn["low"], pn["score"]
    window = (close.index >= start) & ((close.index < end) if end is not None else True)
    years = (close.index[window][-1] - close.index[window][0]).days / 365.25
    lows = confirmed_lows(close.index)
    score_high = score >= score.rolling(26, min_periods=1).max()
    rows = {}
    for sname, (sig, _) in relaxed_signals(pn).items():
        raw_rate = sig[window].sum().sum() / len(TICKERS) / years
        for pick, ent in [("first", sig), ("26w-high", sig & score_high)]:
            for n in BUDGETS:
                eqs, by_bank, invested = [], {}, 0
                for t in TICKERS:
                    eq, tr = _run(close[t], low[t], ent[t], BUDGET_HOLD, start, end,
                                  max_per_year=n, cooldown=int(round(52 / n)))
                    eqs.append(eq)
                    by_bank[t] = tr
                    invested += sum(1 for d in eq.index if any(x["entry"] < d <= x["exit"] for x in tr))
                eq = sum(eqs) / len(eqs)
                trades = [dict(x, ticker=t) for t, tr in by_bank.items() for x in tr]
                r = summarize(eq, trades, years, invested / (len(eq) * len(TICKERS)))
                caught, n_lows, near, n_ent = _capture(by_bank, lows, start, end)
                r["signal wks/bank/yr"] = raw_rate
                r["buys/bank/yr"] = n_ent / len(TICKERS) / years
                r["lows caught"] = f"{caught}/{n_lows}"
                r["buys near low%"] = near / n_ent * 100 if n_ent else np.nan
                rows[f"{sname} | {pick} | {n}/yr"] = r
    return pd.DataFrame(rows).T


def main_relaxed():
    pd.set_option("display.width", 260)
    pn = load_panel()
    for name, (_, (lt, ct)) in relaxed_signals(pn).items():
        print(f"{name}: P(low) >= {lt:.3f}, P(crash) < {ct:.3f}")
    cols = ["signal wks/bank/yr"] + BUDGET_COLS
    for label, (start, end) in STUDY_PERIODS:
        t = relaxed_study(pn, pd.Timestamp(start), pd.Timestamp(end) if end else None)
        print(f"\n=== {label}, hold {BUDGET_HOLD}w, cooldown 52/N weeks ===")
        print(t[cols].to_string(float_format=lambda v: f"{v:.1f}"))


if __name__ == "__main__":
    import sys
    if "budget" in sys.argv[1:]:
        main_budget()
    elif "relaxed" in sys.argv[1:]:
        main_relaxed()
    else:
        main()
