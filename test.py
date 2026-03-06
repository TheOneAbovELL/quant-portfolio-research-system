import matplotlib.pyplot as plt

from src.data_loader import fetch_stock_data
from src.returns import calculate_daily_returns
from src.portfolio import maximize_sharpe_ratio
from src.backtest import rolling_backtest, equal_weight_backtest


tickers = [
"RELIANCE.NS","TCS.NS","HDFCBANK.NS","INFY.NS","ICICIBANK.NS",
"KOTAKBANK.NS","LT.NS","ITC.NS","HINDUNILVR.NS","SBIN.NS",
"BHARTIARTL.NS","AXISBANK.NS","ASIANPAINT.NS","MARUTI.NS","SUNPHARMA.NS",
"TITAN.NS","ULTRACEMCO.NS","WIPRO.NS","NESTLEIND.NS","POWERGRID.NS"
]

prices = fetch_stock_data(tickers)
returns = calculate_daily_returns(prices)


# -------------------------------------------------
# SAMPLE COVARIANCE BACKTEST
# -------------------------------------------------

print("Running Sample Covariance Backtest...")

sample_results = rolling_backtest(
    returns,
    maximize_sharpe_ratio,
    window_size=504,
    cov_method="sample"
)


# -------------------------------------------------
# SHRINKAGE COVARIANCE BACKTEST
# -------------------------------------------------

print("Running Shrinkage Covariance Backtest...")

shrink_results = rolling_backtest(
    returns,
    maximize_sharpe_ratio,
    window_size=504,
    cov_method="shrinkage"
)


# -------------------------------------------------
# EWMA COVARIANCE BACKTEST
# -------------------------------------------------

print("Running EWMA Covariance Backtest...")

ewma_results = rolling_backtest(
    returns,
    maximize_sharpe_ratio,
    window_size=504,
    cov_method="ewma"
)


# -------------------------------------------------
# EQUAL WEIGHT BENCHMARK
# -------------------------------------------------

equal_results = equal_weight_backtest(returns)


# -------------------------------------------------
# PRINT RESULTS
# -------------------------------------------------

def print_results(name, results):
    print("\n=========================================")
    print(f"      {name}")
    print("=========================================")
    print(f"Total Return      : {results['total_return']:.4f}")
    print(f"Annual Return     : {results['annual_return']:.4f}")
    print(f"Annual Volatility : {results['annual_volatility']:.4f}")
    print(f"Sharpe Ratio      : {results['sharpe_ratio']:.4f}")


print_results("SAMPLE COVARIANCE PORTFOLIO", sample_results)
print_results("SHRINKAGE COVARIANCE PORTFOLIO", shrink_results)
print_results("EWMA COVARIANCE PORTFOLIO", ewma_results)
print_results("EQUAL WEIGHT PORTFOLIO", equal_results)


# -------------------------------------------------
# CUMULATIVE RETURN COMPARISON
# -------------------------------------------------

plt.figure(figsize=(10,6))
plt.plot(sample_results["cumulative_returns"], label="Sample Covariance")
plt.plot(shrink_results["cumulative_returns"], label="Shrinkage Covariance")
plt.plot(ewma_results["cumulative_returns"], label="EWMA Covariance")
plt.plot(equal_results["cumulative_returns"], label="Equal Weight")
plt.title("Strategy Comparison")
plt.xlabel("Date")
plt.ylabel("Growth of ₹1")
plt.legend()
plt.show()


# -------------------------------------------------
# WEIGHT STABILITY COMPARISON
# -------------------------------------------------

plt.figure(figsize=(12,6))
for col in sample_results["weights"].columns:
    plt.plot(sample_results["weights"][col], linestyle='--', alpha=0.6)

plt.title("Sample Covariance Weights Over Time")
plt.xlabel("Date")
plt.ylabel("Weight")
plt.show()


plt.figure(figsize=(12,6))
for col in shrink_results["weights"].columns:
    plt.plot(shrink_results["weights"][col], alpha=0.8)

plt.title("Shrinkage Covariance Weights Over Time")
plt.xlabel("Date")
plt.ylabel("Weight")
plt.show()


plt.figure(figsize=(12,6))
for col in ewma_results["weights"].columns:
    plt.plot(ewma_results["weights"][col], alpha=0.8)

plt.title("EWMA Covariance Weights Over Time")
plt.xlabel("Date")
plt.ylabel("Weight")
plt.show()