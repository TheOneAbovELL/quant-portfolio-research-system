import numpy as np
import pandas as pd

from src.alpha_models import momentum_signal

# -------------------------------------------------
# Covariance Selector
# -------------------------------------------------

def get_covariance_matrix(train_data, method="sample"):

    if method == "sample":
        return train_data.cov() * 252

    elif method == "shrinkage":
        from src.portfolio import shrinkage_covariance
        return shrinkage_covariance(train_data)

    elif method == "ewma":
        from src.portfolio import ewma_covariance
        return ewma_covariance(train_data)

    else:
        raise ValueError("Invalid covariance method")


# -------------------------------------------------
# Rolling Optimization Backtest
# -------------------------------------------------

def rolling_backtest(returns, optimizer_func, window_size=504, cov_method="sample"):

    portfolio_returns = []
    dates = []
    weight_history = []

    for i in range(window_size, len(returns) - 1):

        train_data = returns.iloc[i - window_size:i]
        test_data = returns.iloc[i + 1]

        momentum = momentum_signal(train_data)

# use latest momentum estimate as expected return
        from src.alpha_models import get_alpha_signal

        alpha_signal = get_alpha_signal(train_data, model="blended")

        mean_returns = alpha_signal.iloc[-1].fillna(0)
        cov_matrix = get_covariance_matrix(train_data, method=cov_method)

        weights = optimizer_func(mean_returns, cov_matrix)

        weight_history.append(weights)

        daily_portfolio_return = np.dot(weights, test_data)

        portfolio_returns.append(daily_portfolio_return)
        dates.append(returns.index[i + 1])

        weights_df = pd.DataFrame(weight_history, index=dates, columns=returns.columns)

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
    "sharpe_ratio": sharpe_ratio,
    "weights": weights_df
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