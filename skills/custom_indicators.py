import pandas as pd
import pandas_ta as ta

def bias_ema_percentile(close_series, ema_length=200, lookback=252):
    """
    自建指标：计算当前收盘价偏离EMA的幅度，在过去一段时间(lookback)内的历史百分位排名。
    返回的序列范围为 0.0 到 100.0
    """
    
    # 1. 计算指定周期的 EMA
    ema = ta.ema(close_series, length=ema_length)
    
    # 2. 计算乖离率 Bias 幅度
    bias = (close_series - ema) / ema
    
    # 3. 计算在 Lookback 窗口期内的历史百分位 (由于rolling性能问题，需要提供最少的数据点)
    def percentile_rank(window):
        # 窗口期还没满时，也能勉强算算（至少需要2天）
        if len(window) < 2: return 0.0
        current_val = window.iloc[-1]
        # NaN会被自动忽略比较，(window < current_val).sum() 返回比今天低的天数
        return float((window < current_val).sum() / len(window) * 100.0)
        
    rank_series = bias.rolling(window=lookback, min_periods=lookback//4).apply(percentile_rank, raw=False)
    
    # 返回一个带名字的 Series 这是关键，后续长表提取名字！
    name = f"BIAS_EMA{ema_length}_Rank{lookback}"
    rank_series.name = name
    return rank_series
