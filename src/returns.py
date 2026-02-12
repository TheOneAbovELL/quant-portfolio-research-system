import numpy as np

def calculate_daily_returns(price_data):
    returns = price_data.pct_change().dropna()
    return returns


def calculate_annualized_metrics(returns, trading_days=252):
    mean_daily = returns.mean()
    vol_daily = returns.std()

    annual_return = mean_daily * trading_days
    annual_volatility = vol_daily * np.sqrt(trading_days)

    return annual_return, annual_volatility
