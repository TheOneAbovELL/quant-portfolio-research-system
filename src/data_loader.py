import yfinance as yf
import pandas as pd

def fetch_stock_data(tickers, start="2020-01-01", end="2024-01-01"):
    data = yf.download(tickers, start=start, end=end)

    # Extract Close prices (first level of MultiIndex)
    close_prices = data["Close"]

    return close_prices
