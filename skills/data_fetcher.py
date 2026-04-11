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

def fetch_and_store_data(conn, tickers):
    cur = conn.cursor()
    base_start_date = '2020-01-01'
    
    for ticker in tickers:
        cur.execute("SELECT MAX(date) FROM daily_prices WHERE ticker=?", (ticker,))
        row = cur.fetchone()
        start_date = row[0] if row[0] else base_start_date
        
        if row[0]:
            start_dt = datetime.strptime(row[0], '%Y-%m-%d')
            start_date = (start_dt + timedelta(days=1)).strftime('%Y-%m-%d')
            
        if start_date > datetime.now().strftime('%Y-%m-%d'):
            continue
            
        print(f"Fetching {ticker} from {start_date}...")
        try:
            t_obj = yf.Ticker(ticker)
            data = t_obj.history(start=start_date, auto_adjust=False)
            
            if data.empty:
                continue
                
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
        except Exception as e:
            print(f"Error fetching {ticker}: {e}")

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
