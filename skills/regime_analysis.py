"""
Bear Regime Analysis: Analyze QQQ behavior during bear episodes.

Episode definition:
  - START: Close crosses below 200MA
  - END:   Close > 200MA AND close > entry price
  - Everything in between is one episode

Trough = the day with the lowest closing price in the episode.
All "at worst" indicators reference the trough, not max deviation from 200MA.
"""
import os
import sqlite3
import pandas as pd
import numpy as np


def load_price_data(db_path, ticker="QQQ"):
    """Load daily OHLCV data for a ticker from the database."""
    conn = sqlite3.connect(db_path)
    df = pd.read_sql(
        "SELECT date, open, high, low, close, volume FROM daily_prices "
        "WHERE ticker=? ORDER BY date",
        conn, params=(ticker,),
    )
    conn.close()
    if df.empty:
        raise ValueError(f"No data found for {ticker}")
    df["date"] = pd.to_datetime(df["date"])
    df.set_index("date", inplace=True)
    return df


def compute_features(df):
    """Add 200MA, RSI, ROC, rolling std, and 52-week high columns."""
    df = df.copy()
    df["ema200"] = df["close"].ewm(span=200, adjust=False).mean()
    df["std5"] = df["close"].rolling(window=5).std()
    df["std5_ret"] = df["close"].pct_change().rolling(window=5).std() * 100  # 5-day std of daily returns (%)
    df["high_52w"] = df["high"].rolling(window=252, min_periods=1).max()

    # RSI 14
    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df["rsi14"] = 100 - (100 / (1 + rs))

    # ROC 20
    df["roc20"] = df["close"].pct_change(periods=20) * 100

    # Deviation from 200MA (%)
    df["deviation_pct"] = (df["close"] - df["ema200"]) / df["ema200"] * 100

    # Drawdown from 52-week high (%)
    df["dip_from_52w"] = (df["close"] - df["high_52w"]) / df["high_52w"] * 100

    # Flag: below 200MA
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


def analyze_episode(df, ep_info):
    """Compute all metrics for a single bear episode.
    Trough = day with lowest close price in episode.
    """
    s = ep_info["start_idx"]
    e = ep_info["end_idx"]
    entry_price = ep_info["entry_price"]
    is_open = ep_info["is_open"]

    ep = df.iloc[s : e + 1]
    duration = len(ep)

    # -- Duration breakdown --
    days_below_200ma = int(ep["below_200ma"].sum())
    days_above_200ma = duration - days_below_200ma

    # -- Trough: day with lowest closing price --
    trough_idx = ep["close"].idxmin()
    trough_pos = ep.index.get_loc(trough_idx)
    if isinstance(trough_pos, slice):
        trough_pos = trough_pos.start
    trough_price = ep["close"].min()

    # -- Deviation from 200MA --
    max_deviation_pct = ep["deviation_pct"].min()  # most negative
    trough_deviation_pct = ep.loc[trough_idx, "deviation_pct"]

    # -- Drawdown from entry price --
    max_dip_from_entry = ((trough_price - entry_price) / entry_price) * 100

    # -- Drawdown from 52-week high --
    max_dip_from_52w = ep["dip_from_52w"].min()

    # -- Intra-episode drawdown (peak-to-trough within episode) --
    cummax = ep["close"].cummax()
    intra_dd = ((ep["close"] - cummax) / cummax * 100).min()

    # -- Volatility (5-day std of price) --
    std5 = ep["std5"].dropna()
    min_std5 = std5.min() if len(std5) > 0 else np.nan
    max_std5 = std5.max() if len(std5) > 0 else np.nan
    avg_std5 = std5.mean() if len(std5) > 0 else np.nan

    # -- 5-day std error (std of daily returns, %) --
    std5_ret = ep["std5_ret"].dropna()
    min_std5_ret = std5_ret.min() if len(std5_ret) > 0 else np.nan
    max_std5_ret = std5_ret.max() if len(std5_ret) > 0 else np.nan
    avg_std5_ret = std5_ret.mean() if len(std5_ret) > 0 else np.nan

    # -- Volatility at trough (5-day std of returns) --
    std5_ret_at_trough = ep.loc[trough_idx, "std5_ret"]

    # -- Momentum at trough (lowest close) --
    rsi14_at_trough = ep.loc[trough_idx, "rsi14"]
    roc20_at_trough = ep.loc[trough_idx, "roc20"]

    # -- Recovery shape --
    days_to_trough = trough_pos
    days_from_trough_to_exit = duration - 1 - trough_pos

    status = "OPEN" if is_open else "CLOSED"

    return {
        "start_date": ep.index[0].strftime("%Y-%m-%d"),
        "end_date": ep.index[-1].strftime("%Y-%m-%d"),
        "status": status,
        "entry_price": round(entry_price, 2),
        "exit_price": round(ep["close"].iloc[-1], 2),
        "trough_price": round(trough_price, 2),
        "duration_days": duration,
        "days_below_200ma": days_below_200ma,
        "days_above_200ma": days_above_200ma,
        "max_deviation_pct": round(max_deviation_pct, 2),
        "trough_deviation_pct": round(trough_deviation_pct, 2),
        "max_dip_from_entry": round(max_dip_from_entry, 2),
        "max_dip_from_52w_high": round(max_dip_from_52w, 2),
        "max_intra_drawdown": round(intra_dd, 2),
        "min_std5": round(min_std5, 2) if pd.notna(min_std5) else None,
        "max_std5": round(max_std5, 2) if pd.notna(max_std5) else None,
        "avg_std5": round(avg_std5, 2) if pd.notna(avg_std5) else None,
        "min_std5_ret": round(min_std5_ret, 2) if pd.notna(min_std5_ret) else None,
        "max_std5_ret": round(max_std5_ret, 2) if pd.notna(max_std5_ret) else None,
        "avg_std5_ret": round(avg_std5_ret, 2) if pd.notna(avg_std5_ret) else None,
        "std5_ret_at_trough": round(std5_ret_at_trough, 2) if pd.notna(std5_ret_at_trough) else None,
        "rsi14_at_trough": round(rsi14_at_trough, 2) if pd.notna(rsi14_at_trough) else None,
        "roc20_at_trough": round(roc20_at_trough, 2) if pd.notna(roc20_at_trough) else None,
        "days_to_trough": days_to_trough,
        "days_from_trough_to_exit": days_from_trough_to_exit,
    }


def save_results(db_path, results_df):
    """Save episode analysis results to a dedicated DB table."""
    conn = sqlite3.connect(db_path)
    results_df.to_sql("bear_regime_episodes", conn, if_exists="replace", index=False)
    conn.close()


def run_regime_analysis(db_path, ticker="QQQ", min_duration=5):
    """Main entry point for bear regime analysis."""
    print(f"Loading {ticker} data...")
    df = load_price_data(db_path, ticker)
    print(f"  {len(df)} trading days loaded ({df.index[0].date()} to {df.index[-1].date()})")

    print("Computing features...")
    df = compute_features(df)

    print("Identifying bear episodes...")
    raw_episodes = identify_episodes(df)
    print(f"  Found {len(raw_episodes)} raw episodes")

    results = []
    for ep_info in raw_episodes:
        metrics = analyze_episode(df, ep_info)
        if metrics["duration_days"] >= min_duration:
            results.append(metrics)

    results_df = pd.DataFrame(results)
    if results_df.empty:
        print("No episodes found meeting minimum duration criteria.")
        return results_df

    print(f"\n{'='*80}")
    print(f"  BEAR EPISODES: {ticker} (min {min_duration} days)")
    print(f"  Start: close < 200MA | End: close > 200MA AND close > entry price")
    print(f"  Trough = lowest closing price in episode")
    print(f"{'='*80}\n")

    for i, row in results_df.iterrows():
        tag = " ** ONGOING **" if row["status"] == "OPEN" else ""
        print(f"Episode {i+1}: {row['start_date']} to {row['end_date']}{tag}")
        print(f"  Entry / Trough / Exit: {row['entry_price']:.2f} / {row['trough_price']:.2f} / {row['exit_price']:.2f}")
        print(f"  Total duration:        {row['duration_days']} days ({row['days_below_200ma']} below, {row['days_above_200ma']} above 200MA)")
        print(f"  Max deviation (200MA): {row['max_deviation_pct']:+.2f}%")
        print(f"  Trough dev (200MA):    {row['trough_deviation_pct']:+.2f}%")
        print(f"  Max dip from entry:    {row['max_dip_from_entry']:+.2f}%")
        print(f"  Max dip from 52w high: {row['max_dip_from_52w_high']:+.2f}%")
        print(f"  Max intra-drawdown:    {row['max_intra_drawdown']:+.2f}%")
        print(f"  Volatility (std5):     min={row['min_std5']}  max={row['max_std5']}  avg={row['avg_std5']}")
        print(f"  RSI(14) at trough:     {row['rsi14_at_trough']}")
        print(f"  ROC(20) at trough:     {row['roc20_at_trough']}")
        print(f"  Days to trough:        {row['days_to_trough']}")
        print(f"  Days trough->exit:     {row['days_from_trough_to_exit']}")
        print()

    print(f"{'='*80}")
    print("  SUMMARY ACROSS ALL EPISODES")
    print(f"{'='*80}")
    closed = results_df[results_df["status"] == "CLOSED"]
    print(f"  Total episodes:        {len(results_df)} ({len(closed)} closed, {len(results_df) - len(closed)} open)")
    print(f"  Avg duration:          {results_df['duration_days'].mean():.0f} days")
    print(f"  Median duration:       {results_df['duration_days'].median():.0f} days")
    print(f"  Max duration:          {results_df['duration_days'].max()} days")
    print(f"  Avg max deviation:     {results_df['max_deviation_pct'].mean():.2f}%")
    print(f"  Worst max deviation:   {results_df['max_deviation_pct'].min():.2f}%")
    print(f"  Avg max dip from entry:{results_df['max_dip_from_entry'].mean():.2f}%")
    print(f"  Avg max dip from 52wH: {results_df['max_dip_from_52w_high'].mean():.2f}%")
    print()

    save_results(db_path, results_df)
    print(f"Results saved to 'bear_regime_episodes' table in database.")

    return results_df


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    db_path = os.path.join(base_dir, "data", "market_data.db")
    run_regime_analysis(db_path, ticker="QQQ", min_duration=5)
