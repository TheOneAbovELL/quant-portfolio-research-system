import pandas as pd
import numpy as np


# -------------------------------------------------
# Momentum Signal (12-1 Momentum)
# -------------------------------------------------

def momentum_signal(returns, lookback=252, skip=21):
    """
    Classic momentum signal:
    past 12-month return excluding the most recent month
    """

    momentum = returns.rolling(lookback).sum() - returns.rolling(skip).sum()

    return momentum


# -------------------------------------------------
# Volatility Adjusted Momentum
# -------------------------------------------------

def volatility_adjusted_momentum(returns, lookback=252, skip=21):

    momentum = momentum_signal(returns, lookback, skip)

    volatility = returns.rolling(lookback).std()

    signal = momentum / volatility

    return signal


# -------------------------------------------------
# Alpha Signal Selector
# -------------------------------------------------

def get_alpha_signal(returns, model="momentum"):

    if model == "momentum":
        signal = momentum_signal(returns)

    elif model == "vol_adj_momentum":
        signal = volatility_adjusted_momentum(returns)

    elif model == "blended":
        signal = blended_alpha_signal(returns)

    else:
        raise ValueError("Invalid alpha model")

    ranked_signal = rank_signal(signal)

    return ranked_signal
# -------------------------------------------------
# Cross-Sectional Ranking
# -------------------------------------------------

def rank_signal(signal):

    # rank across assets at each time step
    ranked = signal.rank(axis=1, method="average", ascending=False)

    # normalize ranks between 0 and 1
    normalized = (ranked - ranked.min(axis=1).values.reshape(-1,1)) / (
        ranked.max(axis=1).values.reshape(-1,1) - ranked.min(axis=1).values.reshape(-1,1)
    )

    return normalized

# -------------------------------------------------
# Blended Alpha Signal
# -------------------------------------------------

def blended_alpha_signal(returns):

    momentum = momentum_signal(returns)
    vol_adj = volatility_adjusted_momentum(returns)

    blended = 0.5 * momentum + 0.5 * vol_adj

    return blended