import numpy as np
import pandas as pd


# -------------------------------------------------
# Rolling Optimization Backtest
# -------------------------------------------------

def rolling_backtest(returns, optimizer_func, window_size=504):

    portfolio_returns = []
    dates = []

    for i in range(window_size, len(returns) - 1):

        train_data = returns.iloc[i - window_size:i]
        test_data = returns.iloc[i + 1]

        mean_returns = train_data.mean() * 252
        cov_matrix = train_data.cov() * 252

        weights = optimizer_func(mean_returns, cov_matrix)

        daily_portfolio_return = np.dot(weights, test_data)

        portfolio_returns.append(daily_portfolio_return)
        dates.append(returns.index[i + 1])

    portfolio_series = pd.Series(portfolio_returns, index=dates)

    cumulative_returns = (1 + portfolio_series).cumprod()

    total_return = cumulative_returns.iloc[-1] - 1
    annual_return = portfolio_series.mean() * 252
    annual_volatility = portfolio_series.std() * np.sqrt(252)
    sharpe_ratio = annual_return / annual_volatility

    return {
        "portfolio_returns": portfolio_series,
        "cumulative_returns": cumulative_returns,
        "total_return": total_return,
        "annual_return": annual_return,
        "annual_volatility": annual_volatility,
        "sharpe_ratio": sharpe_ratio
    }


# -------------------------------------------------
# Equal Weight Benchmark
# -------------------------------------------------

def equal_weight_backtest(returns):

    num_assets = returns.shape[1]
    equal_weights = np.array([1 / num_assets] * num_assets)

    portfolio_returns = returns.dot(equal_weights)

    cumulative_returns = (1 + portfolio_returns).cumprod()

    total_return = cumulative_returns.iloc[-1] - 1
    annual_return = portfolio_returns.mean() * 252
    annual_volatility = portfolio_returns.std() * np.sqrt(252)
    sharpe_ratio = annual_return / annual_volatility

    return {
        "portfolio_returns": portfolio_returns,
        "cumulative_returns": cumulative_returns,
        "total_return": total_return,
        "annual_return": annual_return,
        "annual_volatility": annual_volatility,
        "sharpe_ratio": sharpe_ratio
    }
