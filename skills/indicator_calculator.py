import os
import json
import sqlite3
import pandas as pd
from skills import custom_indicators

def get_pools_for_ticker(ticker, taxonomy, config):
    """根据多级路由策略，决定该 ticker 算哪些指标池"""
    routing = config.get("routing_rules", {})
    market = taxonomy.get("market", "")
    category = taxonomy.get("category", "")
    
    # 依次检查各级路由匹配 (Ticker -> Category -> Market -> Default)
    if "by_ticker" in routing and ticker in routing["by_ticker"]:
        return routing["by_ticker"][ticker]
        
    if "by_category" in routing and category in routing["by_category"]:
        return routing["by_category"][category]
        
    if "by_market" in routing and market in routing["by_market"]:
        return routing["by_market"][market]
        
    return routing.get("default", [])

def build_and_run_strategy(df, pools_to_run, pools_config):
    """解析所选的池子，直接使用pandas计算并把派生列附在 df 上"""
    custom_tasks = []
    
    # 1. 解析需要计算的标准指标
    for pool_name in pools_to_run:
        indicators = pools_config.get(pool_name, [])
        for ind in indicators:
            kind = ind.get("type", ind.get("kind", ""))
            if kind == "custom":
                custom_tasks.append(ind)
            elif kind == "rsi":
                length = ind.get("length", 14)
                delta = df['close'].diff()
                gain = (delta.where(delta > 0, 0)).rolling(window=length).mean()
                loss = (-delta.where(delta < 0, 0)).rolling(window=length).mean()
                rs = gain / loss
                df[f'RSI_{length}'] = 100 - (100 / (1 + rs))
            elif kind == "ema":
                length = ind.get("length", 50)
                df[f'EMA_{length}'] = df['close'].ewm(span=length, adjust=False).mean()
            elif kind == "macd":
                fast, slow, signal = ind.get("fast", 12), ind.get("slow", 26), ind.get("signal", 9)
                ema_fast = df['close'].ewm(span=fast, adjust=False).mean()
                ema_slow = df['close'].ewm(span=slow, adjust=False).mean()
                macd_line = ema_fast - ema_slow
                signal_line = macd_line.ewm(span=signal, adjust=False).mean()
                df[f'MACD_{fast}_{slow}_{signal}'] = macd_line
                df[f'MACDh_{fast}_{slow}_{signal}'] = macd_line - signal_line
                df[f'MACDs_{fast}_{slow}_{signal}'] = signal_line
            elif kind == "bbands":
                length, std = ind.get("length", 20), ind.get("std", 2.0)
                sma = df['close'].rolling(window=length).mean()
                rolling_std = df['close'].rolling(window=length).std()
                df[f'BBL_{length}_{std}'] = sma - (rolling_std * std)
                df[f'BBM_{length}_{std}'] = sma
                df[f'BBU_{length}_{std}'] = sma + (rolling_std * std)
            elif kind == "roc":
                length = ind.get("length", 10)
                df[f'ROC_{length}'] = df['close'].pct_change(periods=length) * 100
            elif kind == "atr":
                length = ind.get("length", 14)
                high_low = df['high'] - df['low']
                high_close = (df['high'] - df['close'].shift()).abs()
                low_close = (df['low'] - df['close'].shift()).abs()
                tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
                df[f'ATRr_{length}'] = tr.rolling(window=length).mean()
        
    # 2. 运行自定义计算
    for task in custom_tasks:
        func_name = task.get("func")
        kwargs = task.get("kwargs", {})
        if hasattr(custom_indicators, func_name):
            func = getattr(custom_indicators, func_name)
            try:
                result_series = func(df['close'].copy(), **kwargs)
                df[str(result_series.name)] = result_series.values
            except Exception as e:
                print(f"Error computing custom indicator {func_name}: {e}")
        else:
            print(f"Warning: custom indicator function {func_name} not found.")
            
    return df
    
def process_technical_indicators(db_path, config_path):
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
        
    pools_config = config.get("indicator_pools", {})
    
    conn = sqlite3.connect(db_path)
    # 取出有历史数据的独特 ticker，和它们的 market/category 特征（可能从symbols拿特征，但合成资产可能在symbols没有完整结构，我们做个安全映射）
    # 为了简化且兼容虚拟合成资产(V_字头)，我们先拿到真实股票标的的特征
    symbols_df = pd.read_sql("SELECT ticker, market, category FROM symbols", conn).set_index("ticker")
    taxonomies = symbols_df.to_dict(orient="index")
    
    # 找到有数据的全部 ticker
    valid_tickers = [row[0] for row in conn.execute("SELECT DISTINCT ticker FROM daily_prices").fetchall()]
    
    insert_records = []
    
    count = 0
    for ticker in valid_tickers:
        taxonomy = taxonomies.get(ticker, {}) 
        pools_to_run = get_pools_for_ticker(ticker, taxonomy, config)
        
        # 为了不重复拿这大只数据，先判断有没有需要算的池子
        if not pools_to_run:
            continue
            
        # 注意: 取出 df 给 pandas-ta 用，必须小写列名且有时间作为index
        df = pd.read_sql(
            "SELECT date, open, high, low, close, volume FROM daily_prices WHERE ticker=? ORDER BY date",
            conn, params=(ticker,)
        )
        if df.empty or len(df) < 5: continue
        
        # 保留原有的date列，因为存回库需要
        df['datetime'] = pd.to_datetime(df['date'])
        df.set_index('datetime', inplace=True)
        
        # 执行策略计算，结果新列会被 Append 到 df 上
        df_result = build_and_run_strategy(df, pools_to_run, pools_config)
        
        # 找出新出现的派生衍生列（剔除原来的 o/h/l/c/v/date）
        base_cols = {'date', 'open', 'high', 'low', 'close', 'volume'}
        # pandas-ta columns have specific camel or upper casing, extract those not in base
        indicator_cols = [c for c in df_result.columns if str(c).lower() not in base_cols and str(c).lower() != 'datetime']
        
        if not indicator_cols: continue
        
        # 将宽图 (Wide format) 切长(Melt to long format) 以适应统一表结构
        df_result.reset_index(drop=True, inplace=True) 
        df_melted = df_result.melt(id_vars=['date'], value_vars=indicator_cols, var_name='indicator_name', value_name='value')
        df_melted = df_melted.dropna(subset=['value'])
        
        if df_melted.empty: continue
            
        # 组装待插 records
        for _, row in df_melted.iterrows():
            insert_records.append((str(row['date']), ticker, str(row['indicator_name']), float(row['value'])))
            
        count += 1
        if count % 50 == 0:
            print(f"Processed {count} tickers...")
            
    print(f"Writing {len(insert_records)} indicator records to db...")
    # 分批插入防止内存撑爆
    batch_size = 50000
    cur = conn.cursor()
    for i in range(0, len(insert_records), batch_size):
        cur.executemany('''
            INSERT OR REPLACE INTO technical_indicators (date, ticker, indicator_name, value)
            VALUES (?, ?, ?, ?)
        ''', insert_records[i:i+batch_size])
    
    conn.commit()
    conn.close()
    print("Computation Engine Finished.")

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_path = os.path.join(base_dir, 'config', 'indicators.json')
    db_path = os.path.join(base_dir, 'data', 'market_data.db')
    
    print(f"Starting indicator calculator on {db_path}...")
    process_technical_indicators(db_path, config_path)
