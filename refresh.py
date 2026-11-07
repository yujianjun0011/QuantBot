"""
QuantBot refresh pipeline
Usage: python refresh.py
Steps: Data fetch → Cluster synthesis → Indicator calculation → SG bank signals + dashboard
"""
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from skills.data_fetcher import init_db, load_symbols, populate_symbols, fetch_and_store_data
from skills.cluster_synthesizer import synthesize_clusters
from skills.indicator_calculator import process_technical_indicators
from skills import signal_dashboard


def main():
    config_dir = os.path.join(BASE_DIR, 'config')
    db_dir = os.path.join(BASE_DIR, 'data')
    os.makedirs(db_dir, exist_ok=True)

    symbols_path = os.path.join(config_dir, 'symbols.json')
    indicators_path = os.path.join(config_dir, 'indicators.json')
    db_path = os.path.join(db_dir, 'market_data.db')

    # Step 1: Fetch latest market data
    print(f"\n{'='*50}")
    print("  1/4 Fetching market data")
    print(f"{'='*50}")
    conn = init_db(db_path)
    symbols_data = load_symbols(symbols_path)
    all_tickers = populate_symbols(conn, symbols_data)
    fetch_and_store_data(conn, all_tickers)
    conn.close()

    # Step 2: Synthesize virtual cluster indices
    print(f"\n{'='*50}")
    print("  2/4 Synthesizing clusters")
    print(f"{'='*50}")
    synthesize_clusters(db_path)

    # Step 3: Calculate technical indicators
    print(f"\n{'='*50}")
    print("  3/4 Computing indicators")
    print(f"{'='*50}")
    process_technical_indicators(db_path, indicators_path)

    # Step 4: SG bank weekly signals + dashboard
    print(f"\n{'='*50}")
    print("  4/4 SG bank signals + dashboard")
    print(f"{'='*50}")
    signal_dashboard.main()

    print(f"\n{'='*50}")
    print("  All steps completed.")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
