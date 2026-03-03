import numpy as np
from sklearn.covariance import LedoitWolf
from scipy.optimize import minimize
# -------------------------------------------------
# 1. Portfolio Performance
# -------------------------------------------------
def portfolio_performance(weights, mean_returns, cov_matrix):
    portfolio_return = np.dot(weights, mean_returns)
    portfolio_volatility = np.sqrt(
        np.dot(weights.T, np.dot(cov_matrix, weights))
    )
    return portfolio_return, portfolio_volatility
# -------------------------------------------------
# 2. Monte Carlo Simulation
# -------------------------------------------------

def random_portfolios(num_portfolios, mean_returns, cov_matrix, risk_free_rate=0):

    results = []
    weights_record = []
    num_assets = len(mean_returns)

    for _ in range(num_portfolios):
        weights = np.random.random(num_assets)
        weights /= np.sum(weights)

        portfolio_return, portfolio_volatility = portfolio_performance(
            weights, mean_returns, cov_matrix
        )

        sharpe_ratio = (portfolio_return - risk_free_rate) / portfolio_volatility

        results.append([
            portfolio_return,
            portfolio_volatility,
            sharpe_ratio
        ])

        weights_record.append(weights)

    return np.array(results), weights_record


# -------------------------------------------------
# 3. Maximize Sharpe Ratio (Mathematical Optimization)
# -------------------------------------------------

def maximize_sharpe_ratio(mean_returns, cov_matrix, risk_free_rate=0):

    num_assets = len(mean_returns)

    def negative_sharpe(weights):
        portfolio_return = np.dot(weights, mean_returns)
        portfolio_volatility = np.sqrt(
            np.dot(weights.T, np.dot(cov_matrix, weights))
        )
        sharpe = (portfolio_return - risk_free_rate) / portfolio_volatility
        return -sharpe  # Minimize negative Sharpe

    constraints = ({
        'type': 'eq',
        'fun': lambda x: np.sum(x) - 1
    })

    bounds = tuple((0, 1) for _ in range(num_assets))
    initial_guess = num_assets * [1. / num_assets]

    result = minimize(
        negative_sharpe,
        initial_guess,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints
    )

    return result.x


# -------------------------------------------------
# 4. Minimum Variance Portfolio
# -------------------------------------------------

def minimize_variance(mean_returns, cov_matrix):

    num_assets = len(mean_returns)

    def portfolio_variance(weights):
        return np.dot(weights.T, np.dot(cov_matrix, weights))

    constraints = ({
        'type': 'eq',
        'fun': lambda x: np.sum(x) - 1
    })

    bounds = tuple((0, 1) for _ in range(num_assets))
    initial_guess = num_assets * [1. / num_assets]

    result = minimize(
        portfolio_variance,
        initial_guess,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints
    )

    return result.x

# -------------------------------------------------
# Shrinkage Covariance Estimation
# -------------------------------------------------

def shrinkage_covariance(returns):

    lw = LedoitWolf()
    lw.fit(returns)

    # Annualize covariance
    return lw.covariance_ * 252

# -------------------------------------------------
# EWMA Covariance Estimation
# -------------------------------------------------

def ewma_covariance(returns, lambda_decay=0.94):

    returns_array = returns.values
    T, N = returns_array.shape

    # Initialize with sample covariance
    cov_matrix = np.cov(returns_array, rowvar=False)

    for t in range(1, T):
        r_t = returns_array[t].reshape(-1, 1)
        cov_matrix = (
            lambda_decay * cov_matrix
            + (1 - lambda_decay) * (r_t @ r_t.T)
        )

    # Annualize
    return cov_matrix * 252