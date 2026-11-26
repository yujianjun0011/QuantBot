"""
Weekly feature matrix for pivot-similarity models.

Prices are dividend-adjusted (adj_close / close factor applied to OHLC) so
ex-dividend gaps don't look like sell-offs. Every feature at week t uses only
data up to that week's last trading day. `*_pct` columns are rolling
percentile ranks over the previous PCT_WINDOW weeks (inclusive), which
removes level differences between volatile and calm eras.
"""
import sqlite3

import numpy as np
import pandas as pd

from skills.zigzag import DB_PATH, load_weekly, zigzag

BENCHMARK = "^STI"
VIX, TNX = "^VIX", "^TNX"
PCT_WINDOW = 156
PCT_MIN = 52
DIV_LOOKBACK = (26, 4)
DIV_NEAR = 0.03
SWING_THRESHOLD = 0.10
FACTOR_STEP = 1e-4  # smallest adj-factor change treated as a real dividend/split step
TIE_TOL = 1e-5      # relative tolerance for ties in rolling percentiles

FEATURES = [
    "rsi14", "dev_ma40", "roc4", "roc13", "dd_52w", "rise_52w",
    "hv20d", "atr_ratio", "vol_ratio", "macd_hist", "bb_pos", "rs_sti13",
]

NEW_GROUPS = {
    "divergence": ["bull_div", "bear_div"],
    "volume": ["vol_climax4"],
    "swing": ["leg_move_rel", "leg_weeks"],
    "market": ["sti_dev_ma40", "sti_dd_52w"],
    "macro": ["vix_lvl", "vix_chg4", "tnx_chg13"],
}
ALL_FEATURES = FEATURES + [c for g in NEW_GROUPS.values() for c in g]
PERSIST_FEATURES = ["down_streak", "down_ratio8", "wks_since_high52", "wks_below_ma40", "decel"]
EXTRA_FEATURES = ["vix_off_peak4", "vix_off_peak20d", "div_yield", "close_loc", "lower_shadow"] + PERSIST_FEATURES


def _load_daily(conn, ticker):
    df = pd.read_sql(
        "SELECT date, open, high, low, close, volume, adj_close FROM daily_prices "
        "WHERE ticker = ? ORDER BY date",
        conn, params=(ticker,), parse_dates=["date"],
    ).set_index("date")
    factor = (df["adj_close"] / df["close"]).fillna(1.0)
    # Yahoo's factor carries ~1e-6 float noise that differs between downloads. Snap it to a
    # piecewise-constant series that only steps on ex-dates, so exact ties (zero lower
    # shadow, close at the weekly high, ...) survive and every download gives the same features.
    if len(factor):
        step = (factor / factor.shift(1) - 1).abs() > FACTOR_STEP
        step.iloc[0] = True
        factor = factor.where(step).ffill()
    df["close_raw"] = df["close"]
    df["factor"] = factor
    for c in ["open", "high", "low", "close"]:
        df[c] = df[c] * factor
    return df


def _trailing_dividend_yield(daily, days=365, min_div=0.001):
    """Trailing dividend yield on unadjusted close, dividends implied by adj-factor jumps.

    Yahoo's adj factor steps up on each ex-date: f[e-1] = f[e] * (1 - D / close[e-1]).
    """
    f, c = daily["factor"], daily["close_raw"]
    frac = 1 - f.shift(1) / f
    div = (c.shift(1) * frac).where(frac > min_div, 0.0).fillna(0.0)
    trailing = div.rolling(f"{days}D").sum()
    return trailing / c


def _us_known(s):
    s = s.dropna().copy()
    s.index = s.index + pd.Timedelta(days=1)
    return s


def _to_weekly(daily):
    return daily.resample("W-FRI").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    ).dropna(subset=["close"])


def _rsi(close, n=14):
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / down)


def _pct_rank(a):
    """Rank of the last value among the earlier ones; ties within float noise count half."""
    x, h = a[-1], a[:-1]
    tol = TIE_TOL * max(1.0, abs(x))
    return (h < x - tol).mean() + 0.5 * (np.abs(h - x) <= tol).mean()


def _rolling_pct(s, window=PCT_WINDOW, min_periods=PCT_MIN):
    return s.rolling(window, min_periods=min_periods).apply(_pct_rank, raw=True)


def _divergence(close, rsi, lookback=DIV_LOOKBACK, near=DIV_NEAR):
    """RSI divergence vs the extreme close in weeks [t-lookback[0], t-lookback[1]]."""
    c, r = close.to_numpy(), rsi.to_numpy()
    bull, bear = np.full(len(c), np.nan), np.full(len(c), np.nan)
    far, close_gap = lookback
    for t in range(far, len(c)):
        seg = slice(t - far, t - close_gap + 1)
        lo = t - far + np.nanargmin(c[seg])
        hi = t - far + np.nanargmax(c[seg])
        bull[t] = max(0.0, r[t] - r[lo]) if c[t] <= c[lo] * (1 + near) else 0.0
        bear[t] = max(0.0, r[hi] - r[t]) if c[t] >= c[hi] * (1 - near) else 0.0
    return pd.Series(bull, close.index), pd.Series(bear, close.index)


def _swing_position(ticker, index, threshold=SWING_THRESHOLD):
    """Current leg relative to the last pivot confirmed by week t (unadjusted prices)."""
    weekly = load_weekly(ticker).reindex(index)
    piv = zigzag(weekly.dropna(subset=["close"]), threshold)
    piv = piv[piv["confirmed"]].reset_index(drop=True)
    pos = index.get_indexer(piv["date"])
    cpos = index.get_indexer(piv["confirm_date"])
    swings = piv["swing_pct"].abs().to_numpy()
    close = weekly["close"].to_numpy()
    rel, weeks = np.full(len(index), np.nan), np.full(len(index), np.nan)
    for t in range(len(index)):
        k = np.searchsorted(cpos, t, side="right") - 1
        if k < 1:
            continue
        typical = np.nanmedian(swings[1:k + 1])
        rel[t] = (close[t] / piv.at[k, "price"] - 1) * 100 / typical
        weeks[t] = t - pos[k]
    return pd.Series(rel, index), pd.Series(weeks, index)


def weekly_features(ticker, db_path=DB_PATH):
    with sqlite3.connect(db_path) as conn:
        daily = _load_daily(conn, ticker)
        bench = _load_daily(conn, BENCHMARK)
        # US closes land ~12h after the SGX close on the same date: a US close dated D
        # is first known on SGX date D+1. Re-dating by one calendar day (rather than
        # shifting one row) also holds intraday, before the next US row exists.
        vix = _us_known(_load_daily(conn, VIX)["close"])
        tnx = _us_known(_load_daily(conn, TNX)["close"])

    w = _to_weekly(daily)
    c = w["close"]
    f = pd.DataFrame(index=w.index)

    f["rsi14"] = _rsi(c)
    f["dev_ma40"] = c / c.rolling(40).mean() - 1
    f["roc4"] = c.pct_change(4)
    f["roc13"] = c.pct_change(13)
    f["dd_52w"] = c / w["high"].rolling(52).max() - 1
    f["rise_52w"] = c / w["low"].rolling(52).min() - 1

    daily_ret = daily["close"].pct_change()
    hv = daily_ret.rolling(20).std() * np.sqrt(252)
    f["hv20d"] = hv.resample("W-FRI").last().reindex(w.index)

    prev_c = c.shift(1)
    tr = pd.concat([w["high"] - w["low"], (w["high"] - prev_c).abs(), (w["low"] - prev_c).abs()], axis=1).max(axis=1)
    f["atr_ratio"] = tr.ewm(alpha=1 / 14, adjust=False).mean() / c

    vol = w["volume"].replace(0, np.nan)
    f["vol_ratio"] = vol / vol.rolling(20).mean()

    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c

    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    f["bb_pos"] = (c - (mid - 2 * sd)) / (4 * sd)

    bench_c = _to_weekly(bench)["close"].reindex(w.index).ffill()
    f["rs_sti13"] = f["roc13"] - bench_c.pct_change(13)

    f["bull_div"], f["bear_div"] = _divergence(c, f["rsi14"])
    f["vol_climax4"] = f["vol_ratio"].rolling(4).max()
    f["leg_move_rel"], f["leg_weeks"] = _swing_position(ticker, w.index)
    f["sti_dev_ma40"] = bench_c / bench_c.rolling(40).mean() - 1
    f["sti_dd_52w"] = bench_c / bench_c.rolling(52).max() - 1
    sti_ma40 = bench_c.rolling(40).mean()
    f["sti_ma40_slope8"] = sti_ma40 / sti_ma40.shift(8) - 1
    vix_w = vix.resample("W-FRI").last().reindex(w.index).ffill()
    tnx_w = tnx.resample("W-FRI").last().reindex(w.index).ffill()
    f["vix_lvl"] = vix_w
    f["vix_chg4"] = vix_w / vix_w.shift(4) - 1
    f["tnx_chg13"] = tnx_w - tnx_w.shift(13)
    f["vix_off_peak4"] = vix_w / vix_w.rolling(4).max() - 1
    vix_d = vix.dropna()
    f["vix_off_peak20d"] = (vix_d / vix_d.rolling(20).max() - 1).resample("W-FRI").last().reindex(w.index).ffill()
    down = (c < c.shift(1)).astype(int)
    f["down_streak"] = down.groupby((down == 0).cumsum()).cumsum()
    f["down_ratio8"] = down.rolling(8).mean()
    f["wks_since_high52"] = c.rolling(52).apply(lambda a: len(a) - 1 - np.argmax(a), raw=True)
    below = (c < c.rolling(40).mean()).astype(int)
    f["wks_below_ma40"] = below.groupby((below == 0).cumsum()).cumsum()
    f["decel"] = f["roc4"] - f["roc4"].shift(4)
    rng = (w["high"] - w["low"]).replace(0, np.nan)
    f["close_loc"] = (c - w["low"]) / rng
    f["lower_shadow"] = (np.minimum(w["open"], c) - w["low"]) / rng
    f["div_yield"] = _trailing_dividend_yield(daily).resample("W-FRI").last().reindex(w.index)

    for col in ALL_FEATURES + EXTRA_FEATURES:
        f[f"{col}_pct"] = _rolling_pct(f[col])

    f["close"] = c
    f["low"] = w["low"]
    f.insert(0, "ticker", ticker)
    return f.reset_index().rename(columns={"index": "date"})


def build_features(tickers):
    return pd.concat([weekly_features(t) for t in tickers], ignore_index=True)


if __name__ == "__main__":
    feats = build_features(["D05.SI", "O39.SI", "U11.SI"])
    pct_cols = [f"{c}_pct" for c in ALL_FEATURES]
    print(feats.groupby("ticker")["date"].agg(["min", "max", "count"]))
    print("\nFirst week with all features:",
          feats.dropna(subset=pct_cols).groupby("ticker")["date"].min().to_dict())
    print("\nRaw feature summary:")
    print(feats[ALL_FEATURES].describe().T[["mean", "std", "min", "max"]].round(3).to_string())
    print("\nCorrelation of percentile features (|r| > 0.7):")
    corr = feats[pct_cols].corr()
    pairs = [(a, b, round(corr.loc[a, b], 2)) for i, a in enumerate(pct_cols)
             for b in pct_cols[i + 1:] if abs(corr.loc[a, b]) > 0.7]
    for p in pairs:
        print(" ", p)
