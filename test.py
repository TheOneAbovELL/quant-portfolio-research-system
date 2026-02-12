import matplotlib.pyplot as plt

from src.data_loader import fetch_stock_data
from src.returns import calculate_daily_returns
from src.portfolio import maximize_sharpe_ratio
from src.backtest import rolling_backtest, equal_weight_backtest


tickers = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS"]

prices = fetch_stock_data(tickers)
returns = calculate_daily_returns(prices)

# Rolling Optimized Strategy
rolling_results = rolling_backtest(
    returns,
    maximize_sharpe_ratio,
    window_size=504
)

# Equal Weight Benchmark
equal_results = equal_weight_backtest(returns)

print("\n=========================================")
print("      ROLLING OPTIMIZED PORTFOLIO")
print("=========================================")
print(f"Total Return      : {rolling_results['total_return']:.4f}")
print(f"Annual Return     : {rolling_results['annual_return']:.4f}")
print(f"Annual Volatility : {rolling_results['annual_volatility']:.4f}")
print(f"Sharpe Ratio      : {rolling_results['sharpe_ratio']:.4f}")

print("\n=========================================")
print("         EQUAL WEIGHT PORTFOLIO")
print("=========================================")
print(f"Total Return      : {equal_results['total_return']:.4f}")
print(f"Annual Return     : {equal_results['annual_return']:.4f}")
print(f"Annual Volatility : {equal_results['annual_volatility']:.4f}")
print(f"Sharpe Ratio      : {equal_results['sharpe_ratio']:.4f}")

# Plot Comparison
plt.figure(figsize=(10,6))
plt.plot(rolling_results["cumulative_returns"], label="Rolling Optimized")
plt.plot(equal_results["cumulative_returns"], label="Equal Weight")
plt.title("Strategy Comparison")
plt.xlabel("Date")
plt.ylabel("Growth of ₹1")
plt.legend()
plt.show()
