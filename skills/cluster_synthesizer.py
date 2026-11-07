import os
import sqlite3
import pandas as pd
import numpy as np

def synthesize_clusters(db_path):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    
    # 获取所有的市场、分类和子分类
    cur.execute("SELECT DISTINCT market, category, sub_category FROM symbols")
    groups = cur.fetchall()
    
    # 自定义某些特定集群的虚拟ticker名称
    v_ticker_map = {
        'm7': 'V_M7',
        'Nuclear_Power': 'V_NUCLEAR',
        'Low_Altitude': 'V_LOWALT',
    }
    
    for market, cat, sub_cat in groups:
        if market == 'macro_market':
            continue
        if sub_cat:
            group_name = sub_cat
            cur.execute("SELECT ticker FROM symbols WHERE market=? AND category=? AND sub_category=?", (market, cat, sub_cat))
        else:
            # 对于主分类，将市场名拼接作为前缀避免不同市场的分类重名（例如美股benchmarks与A股benchmarks）
            group_name = f"{market}_{cat}"
            cur.execute("SELECT ticker FROM symbols WHERE market=? AND category=? AND sub_category=''", (market, cat))
                
        tickers = [r[0] for r in cur.fetchall()]
        if not tickers:
            continue
            
        v_ticker = v_ticker_map.get(group_name, f"V_{group_name.upper().replace('_', '')}")
        
        placeholders = ','.join(['?'] * len(tickers))
        df = pd.read_sql(f"SELECT date, ticker, close FROM daily_prices WHERE ticker IN ({placeholders}) ORDER BY date", conn, params=tickers)
        
        if df.empty:
            continue
            
        pivot_df = df.pivot(index='date', columns='ticker', values='close')
        # 增加参数以移除后续版本的 pandas warning
        returns = pivot_df.ffill().pct_change()
        avg_returns = returns.mean(axis=1).dropna()
        
        if avg_returns.empty:
            continue
            
        synth_prices = (1 + avg_returns).cumprod() * 100
        start_date = avg_returns.index[0]
        prev_dates = pivot_df.index[pivot_df.index < start_date]
        if len(prev_dates) > 0:
            synth_prices.loc[prev_dates[-1]] = 100
            
        synth_prices = synth_prices.sort_index()
        
        records = [(date_val, v_ticker, float(p), float(p), float(p), float(p), 0.0) for date_val, p in synth_prices.items()]

        cur.executemany('''
            INSERT OR REPLACE INTO daily_prices (date, ticker, open, high, low, close, volume)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', records)

        # Auto-register synthetic ticker in symbols table for indicator routing
        cur.execute('''
            INSERT OR REPLACE INTO symbols (ticker, market, category, sub_category)
            VALUES (?, ?, ?, ?)
        ''', (v_ticker, market, cat, sub_cat))

        conn.commit()
        print(f"Synthesized {v_ticker} with {len(records)} days of data.")

    conn.close()

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    db_path = os.path.join(base_dir, 'data', 'market_data.db')
    print(f"Synthesizing clusters in {db_path}...")
    synthesize_clusters(db_path)
