import os
import json
import sqlite3
import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta

def init_db(db_path):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    # 丢弃旧的表结构，增加 market 字段
    cur.execute('DROP TABLE IF EXISTS symbols')
    cur.execute('''
        CREATE TABLE symbols (
            ticker TEXT PRIMARY KEY,
            market TEXT,
            category TEXT,
            sub_category TEXT
        )
    ''')
    cur.execute('''
        CREATE TABLE IF NOT EXISTS daily_prices (
            date TEXT,
            ticker TEXT,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            volume REAL,
            PRIMARY KEY (date, ticker)
        )
    ''')
    cur.execute('''
        CREATE TABLE IF NOT EXISTS technical_indicators (
            date TEXT,
            ticker TEXT,
            indicator_name TEXT,
            value REAL,
            PRIMARY KEY (date, ticker, indicator_name)
        )
    ''')
    conn.commit()
    return conn

def load_symbols(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def populate_symbols(conn, symbols_data):
    cur = conn.cursor()
    records = []
    # 适配新的3层结构: market -> category -> sub_category
    for market, categories in symbols_data.items():
        if not isinstance(categories, dict):
            continue
        for cat, items in categories.items():
            if isinstance(items, list):
                # 没有 sub_category 的情况
                for t in items:
                    records.append((t, market, cat, ''))
            elif isinstance(items, dict):
                # 有 sub_category 的情况
                for sub_cat, sub_items in items.items():
                    for t in sub_items:
                        records.append((t, market, cat, sub_cat))
                        
    cur.executemany('''
        INSERT OR REPLACE INTO symbols (ticker, market, category, sub_category)
        VALUES (?, ?, ?, ?)
    ''', records)
    conn.commit()
    return [r[0] for r in records]

def _fetch_range(cur, conn, ticker, start_date, end_date=None):
    """Fetch and store data for a ticker within a date range."""
    today = datetime.now().strftime('%Y-%m-%d')
    if start_date > today:
        return 0

    label = f"{start_date} to {end_date}" if end_date else f"{start_date} onward"
    print(f"  Fetching {ticker} ({label})...")
    try:
        t_obj = yf.Ticker(ticker)
        kwargs = {"start": start_date, "auto_adjust": False}
        if end_date:
            kwargs["end"] = end_date
        data = t_obj.history(**kwargs)

        if data.empty:
            return 0

        records = []
        for date_idx, row_data in data.iterrows():
            date_val = date_idx.strftime('%Y-%m-%d')
            records.append((
                date_val,
                ticker,
                float(row_data['Open']),
                float(row_data['High']),
                float(row_data['Low']),
                float(row_data['Close']),
                float(row_data['Volume'])
            ))

        cur.executemany('''
            INSERT OR REPLACE INTO daily_prices (date, ticker, open, high, low, close, volume)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', records)
        conn.commit()
        return len(records)
    except Exception as e:
        print(f"  Error fetching {ticker}: {e}")
        return 0


def fetch_and_store_data(conn, tickers, base_start_date='2016-01-01'):
    cur = conn.cursor()

    for ticker in tickers:
        cur.execute("SELECT MIN(date), MAX(date) FROM daily_prices WHERE ticker=?", (ticker,))
        row = cur.fetchone()
        min_date, max_date = row[0], row[1]

        if not min_date:
            # No data at all — fetch full range
            _fetch_range(cur, conn, ticker, base_start_date)
            continue

        # Backfill: fetch from base_start_date to earliest existing date
        if base_start_date < min_date:
            _fetch_range(cur, conn, ticker, base_start_date, end_date=min_date)

        # Forward: fetch from latest existing date + 1 day onward
        next_day = (datetime.strptime(max_date, '%Y-%m-%d') + timedelta(days=1)).strftime('%Y-%m-%d')
        _fetch_range(cur, conn, ticker, next_day)

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_path = os.path.join(base_dir, 'config', 'symbols.json')
    db_dir = os.path.join(base_dir, 'data')
    os.makedirs(db_dir, exist_ok=True)
    db_path = os.path.join(db_dir, 'market_data.db')
    
    print(f"Initializing DB at {db_path}...")
    conn = init_db(db_path)
    symbols_data = load_symbols(config_path)
    all_tickers = populate_symbols(conn, symbols_data)
    fetch_and_store_data(conn, all_tickers)
    conn.close()
    print("Data fetching completed.")
