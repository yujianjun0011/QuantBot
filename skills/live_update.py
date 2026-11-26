"""
Live update of the SG bank signal dashboard.

Scheduled (Windows Task Scheduler, SGT):
  Mon-Fri 16:50  py -m skills.live_update           intraday estimate, 10 min before the SGX close
  Fri     18:00  py -m skills.live_update --close   final weekly close

Each run refreshes only the inputs the signals need (3 banks, STI, VIX, 10Y), recomputes
all signals and rebuilds output/sg_banks_signal_dashboard.html. On Fridays (or with
--archive) it also:
  - saves a dashboard snapshot to output/archive/sg_banks_signal_dashboard_<week>_<kind>.html
  - appends this week's per-bank state to the append-only table signal_log
kind = "intraday" (16:50 run, what you would act on at the closing auction) or "close".
The first record for a (week, ticker, kind) is kept; reruns never overwrite it. After a data
correction (e.g. a missed dividend adjustment), rerun with --fix: it logs and archives the
corrected state as kind "<kind>_fix" next to the original record instead of replacing it.
If the machine was off on a Friday, --backfill <Friday> logs that week afterwards as kind
"close_late" (weekly rows are point-in-time; no dashboard snapshot can be rebuilt for it).
"""
import argparse
import json
import os
import shutil
import sqlite3
import subprocess
from datetime import datetime, timedelta

import pandas as pd
import yfinance as yf

from skills.bank_signals import EXITS, RULES, compute, save, summarize_latest, utf8_stdout
from skills.data_fetcher import ensure_price_table, fetch_and_store_data
from skills.pivot_model import TICKERS
from skills.signal_dashboard import OUT_FILE, build
from skills.zigzag import DB_PATH, OUTPUT_DIR

INPUTS = TICKERS + ["^STI", "^VIX", "^TNX"]
ARCHIVE_DIR = os.path.join(OUTPUT_DIR, "archive")
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STALE_DAYS = 7

LOG_COLS = ["week", "ticker", "kind", "logged_at", "price_time", "git_rev", "close", "p_low", "p_crash", "p_high",
            "low_ok", "main_path", "panic_path", "reversal", "signal_steady", "signal_aggressive",
            "steady_action", "aggressive_action", "steady_add", "verdict", "thresholds", "open_tranches"]


def _price_time():
    """Timestamp of the latest intraday SGX quote Yahoo returns (it may lag the clock)."""
    try:
        h = yf.Ticker(TICKERS[0]).history(period="1d", interval="1m")
        return h.index[-1].tz_convert("Asia/Singapore").strftime("%Y-%m-%d %H:%M") if len(h) else None
    except Exception:
        return None


def _git_rev():
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=BASE_DIR,
                             capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "skills", "config"], cwd=BASE_DIR,
                               capture_output=True, text=True).stdout.strip()
        return rev + ("+dirty" if dirty else "")
    except Exception:
        return None


def _open_tranches(res, t, week=None, close=None):
    """Tranches still held. With `week` (a past week), held as of that week, priced at its close."""
    out = []
    for k in RULES:
        tr = res.trades[k]
        tr = tr[tr["ticker"] == t]
        if week is None:
            rows = tr[tr[[f"open_{s}" for s in EXITS]].any(axis=1)]
        else:
            held = pd.concat([tr[f"open_{s}"] | (tr[f"exit_{s}"] > week) for s in EXITS], axis=1).any(axis=1)
            rows = tr[(tr["entry"] <= week) & held]
        for x in rows.to_dict("records"):
            added = x["add_date"] == x["add_date"] and (week is None or x["add_date"] <= week)
            rec = {"rule": k, "entry": str(x["entry"].date()), "entry_px": round(x["entry_px"], 4),
                   "add": str(x["add_date"].date()) if added else None}
            if week is None:
                rec.update({f"ret_{s}": round(x[f"ret_{s}"], 4) for s in EXITS})
            else:
                rec["ret_at_week"] = round(close / x["entry_px"] - 1, 4)
            out.append(rec)
    return out


def log_week(res, kind, price_time, db_path=DB_PATH, week=None):
    """Log one week's per-bank state. `week` backfills a past (missed) week from today's run."""
    wk = res.as_of if week is None else week
    last = res.weekly[res.weekly["date"] == wk]
    if last.empty:
        raise ValueError(f"No weekly rows for {wk.date()}")
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rev, thr = _git_rev(), json.dumps({k: round(float(v), 4) for k, v in res.thresholds.items()})
    rows = []
    for r in last.to_dict("records"):
        rows.append((str(wk.date()), r["ticker"], kind, now, price_time, rev, float(r["close"]),
                     float(r["p_low"]), float(r["p_crash"]), float(r["p_high"]),
                     int(r["low_ok"]), int(r["main_path"]), int(r["panic_path"]), int(r["reversal"]),
                     int(r["signal_steady"]), int(r["signal_aggressive"]), r["steady_action"],
                     r["aggressive_action"], int(r["steady_add"]), r["verdict"], thr,
                     json.dumps(_open_tranches(res, r["ticker"], week, r["close"]) if week is not None
                                else _open_tranches(res, r["ticker"]), ensure_ascii=False)))
    with sqlite3.connect(db_path) as conn:
        _ensure_log(conn)
        cur = conn.executemany(f"INSERT OR IGNORE INTO signal_log ({', '.join(LOG_COLS)}) "
                               f"VALUES ({', '.join('?' * len(LOG_COLS))})", rows)
        return cur.rowcount


def _ensure_log(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS signal_log (
        week TEXT, ticker TEXT, kind TEXT, logged_at TEXT, price_time TEXT, git_rev TEXT, close REAL,
        p_low REAL, p_crash REAL, p_high REAL, low_ok INT, main_path INT, panic_path INT, reversal INT,
        signal_steady INT, signal_aggressive INT, steady_action TEXT, aggressive_action TEXT, steady_add INT,
        verdict TEXT, thresholds TEXT, open_tranches TEXT, PRIMARY KEY (week, ticker, kind))""")


def import_log_csv(path, db_path=DB_PATH):
    """Load an exported signal_log (the cloud job keeps it as CSV in git); existing rows win."""
    if not os.path.exists(path):
        return 0
    df = pd.read_csv(path, encoding="utf-8")
    rows = df[LOG_COLS].astype(object).where(df[LOG_COLS].notna(), None).values.tolist()
    with sqlite3.connect(db_path) as conn:
        _ensure_log(conn)
        cur = conn.executemany(f"INSERT OR IGNORE INTO signal_log ({', '.join(LOG_COLS)}) "
                               f"VALUES ({', '.join('?' * len(LOG_COLS))})", rows)
        return cur.rowcount


def export_log_csv(path, db_path=DB_PATH):
    with sqlite3.connect(db_path) as conn:
        _ensure_log(conn)
        df = pd.read_sql(f"SELECT {', '.join(LOG_COLS)} FROM signal_log ORDER BY week, ticker, kind", conn)
    # Fixed float format: pandas' default repr differs between Windows and Linux in the last
    # digit, which would rewrite every old row of this append-only file when platforms alternate.
    df.to_csv(path, index=False, encoding="utf-8", lineterminator="\n", float_format="%.10g")
    return len(df)


def check_fresh(db_path=DB_PATH, max_age_days=STALE_DAYS):
    """Fail loudly (non-zero exit) if any input series did not update, e.g. Yahoo blocked us."""
    cutoff = (datetime.now() - timedelta(days=max_age_days)).strftime("%Y-%m-%d")
    with sqlite3.connect(db_path) as conn:
        last = dict(conn.execute(f"SELECT ticker, MAX(date) FROM daily_prices WHERE ticker IN "
                                 f"({', '.join('?' * len(INPUTS))}) GROUP BY ticker", INPUTS).fetchall())
    stale = {t: last.get(t) for t in INPUTS if (last.get(t) or "") < cutoff}
    if stale:
        raise SystemExit(f"Stale or missing price data (latest date per ticker): {stale}")


def archive(res, kind):
    os.makedirs(ARCHIVE_DIR, exist_ok=True)
    dst = os.path.join(ARCHIVE_DIR, f"sg_banks_signal_dashboard_{res.as_of.date()}_{kind}.html")
    if os.path.exists(dst):
        return dst, False
    shutil.copyfile(OUT_FILE, dst)
    return dst, True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--close", action="store_true", help="final run after the close (kind=close)")
    ap.add_argument("--archive", dest="archive", action="store_true", default=None, help="force archive + log")
    ap.add_argument("--no-archive", dest="archive", action="store_false", help="never archive / log")
    ap.add_argument("--backfill", metavar="WEEK",
                    help="also log a missed past week (Friday date) as kind 'close_late' (no snapshot)")
    ap.add_argument("--history-start", metavar="DATE",
                    help="fetch full history from DATE for inputs missing it (fresh cloud database)")
    ap.add_argument("--log-csv", metavar="PATH",
                    help="signal_log kept as CSV: imported before the run, re-exported after it")
    ap.add_argument("--fix", action="store_true",
                    help="data-correction rerun: archive + log as kind '<kind>_fix', keeping the original")
    args = ap.parse_args()
    utf8_stdout()
    kind = ("close" if args.close else "intraday") + ("_fix" if args.fix else "")
    now = datetime.now()
    print(f"\n==== live_update {kind} {now:%Y-%m-%d %H:%M:%S} ====")

    with sqlite3.connect(DB_PATH) as conn:
        ensure_price_table(conn)
        if args.history_start:
            fetch_and_store_data(conn, INPUTS, base_start_date=args.history_start)
        else:
            fetch_and_store_data(conn, INPUTS)
    check_fresh()
    if args.log_csv:
        print(f"signal_log rows imported from {args.log_csv}: {import_log_csv(args.log_csv)}")
    price_time = _price_time()
    res = compute()
    save(res)

    with sqlite3.connect(DB_PATH) as conn:
        last_bar = conn.execute("SELECT MAX(date) FROM daily_prices WHERE ticker = ?", (TICKERS[0],)).fetchone()[0]
    if kind.endswith("_fix"):
        stamp = ("", f"数据修正重算：使用截至 {last_bar} 的数据，更新于 {now:%Y-%m-%d %H:%M}。"
                     f"原始记录保留在同一周的存档中。")
    elif kind == "intraday" and now.time() >= datetime.strptime("17:10", "%H:%M").time():
        stamp = ("", f"收盘后补跑：使用截至 {last_bar} 的数据，更新于 {now:%Y-%m-%d %H:%M}"
                     f"{'（本周尚未结束，周线按目前为止的数据计算）' if res.as_of.date() > now.date() else ''}。")
    elif kind == "intraday":
        stamp = ("live", f"盘中预估：行情截至 {price_time or last_bar}（Yahoo 新加坡行情可能延迟），"
                         f"更新于 {now:%Y-%m-%d %H:%M}。本周尚未收盘，周线按目前为止的数据计算，信号以周五收盘为准。")
    else:
        stamp = ("", f"收盘版：使用 {last_bar} 收盘数据，更新于 {now:%Y-%m-%d %H:%M}。")
    build(res, stamp)
    print(summarize_latest(res))
    print(f"Dashboard: {OUT_FILE}")

    # Missed runs are started late by Task Scheduler (StartWhenAvailable). Only archive when the
    # snapshot still means what its kind says: intraday = Friday before the close; close = the
    # finished week is still the latest one (Fri evening to Sun, before Monday's bars exist).
    if args.archive is not None:
        do_archive = args.archive
    elif args.fix:
        do_archive = True
    elif kind == "intraday":
        do_archive = now.weekday() == 4 and now.time() < datetime.strptime("17:00", "%H:%M").time()
    else:
        do_archive = now.weekday() in (4, 5, 6) and res.as_of.date() <= now.date()
    if args.backfill:
        n = log_week(res, "close_late", None, week=pd.Timestamp(args.backfill))
        print(f"Backfilled week {args.backfill} as close_late; signal_log rows added: {n}")
    if not do_archive:
        print("No archive / signal_log for this run.")
    if do_archive:
        dst, new = archive(res, kind)
        n = log_week(res, kind, price_time)
        print(f"Archive: {dst} ({'saved' if new else 'already existed, kept'}); signal_log rows added: {n}")

    if args.log_csv:
        print(f"signal_log exported to {args.log_csv}: {export_log_csv(args.log_csv)} rows")


if __name__ == "__main__":
    main()
