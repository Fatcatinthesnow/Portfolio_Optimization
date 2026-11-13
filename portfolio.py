"""Portfolio optimization helpers: data loading, mean-variance, risk parity, backtesting."""

from pathlib import Path

import cvxpy as cp
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize

TRADING_DAYS = 252  # approximate number of trading days in a year


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_prices(tickers, start, end, cache_path=None):
    """Daily closing prices, one column per ticker, in the order given.

    If ``cache_path`` exists it is read instead of downloading, so results are
    reproducible (Yahoo revises adjusted prices over time). Delete the file to
    refresh the data.
    """
    if cache_path is not None and Path(cache_path).exists():
        prices = pd.read_csv(cache_path, index_col=0, parse_dates=True)
    else:
        prices = yf.download(tickers, start=start, end=end, auto_adjust=True)["Close"]
        if cache_path is not None:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            prices.to_csv(cache_path)
    # yfinance sorts columns alphabetically; reorder so labels always line up.
    return prices[list(tickers)].dropna()


def to_returns(prices):
    """Simple daily returns (percent change as a decimal)."""
    return prices.pct_change().dropna()


def annualize(returns):
    """Annualized expected returns and covariance matrix from daily returns."""
    return returns.mean() * TRADING_DAYS, returns.cov() * TRADING_DAYS


# ---------------------------------------------------------------------------
# Portfolio statistics
# ---------------------------------------------------------------------------

def portfolio_stats(weights, mu, cov, rf=0.0):
    """Return (expected return, volatility, Sharpe ratio) for a weight vector."""
    w = np.asarray(weights)
    ret = float(np.asarray(mu) @ w)
    vol = float(np.sqrt(w @ np.asarray(cov) @ w))
    return ret, vol, (ret - rf) / vol


def risk_contributions(weights, cov):
    """Each asset's contribution to total portfolio variance (sums to w'Σw)."""
    w = np.asarray(weights)
    return w * (np.asarray(cov) @ w)


# ---------------------------------------------------------------------------
# Mean-variance optimization (long-only, fully invested)
# ---------------------------------------------------------------------------

def _cov_param(cov):
    # psd_wrap tells cvxpy the sample covariance is PSD, avoiding spurious
    # numerical errors from tiny negative eigenvalues.
    return cp.psd_wrap(np.asarray(cov))


def min_variance_portfolio(cov):
    """Global minimum-variance portfolio."""
    n = len(cov)
    w = cp.Variable(n)
    cp.Problem(cp.Minimize(cp.quad_form(w, _cov_param(cov))),
               [cp.sum(w) == 1, w >= 0]).solve()
    return np.clip(w.value, 0, None) / np.clip(w.value, 0, None).sum()


def min_variance_for_return(mu, cov, target_return):
    """Lowest-variance portfolio that hits ``target_return`` exactly."""
    n = len(mu)
    w = cp.Variable(n)
    constraints = [cp.sum(w) == 1, w >= 0, np.asarray(mu) @ w == target_return]
    cp.Problem(cp.Minimize(cp.quad_form(w, _cov_param(cov))), constraints).solve()
    return np.clip(w.value, 0, None) / np.clip(w.value, 0, None).sum()


def efficient_frontier(mu, cov, n_points=50):
    """Efficient frontier from the min-variance portfolio up to the highest-return asset.

    Returns a DataFrame with columns ``return``, ``risk`` and one weight column
    per asset. Portfolios below the min-variance point are excluded because
    they are not efficient (same risk is available with a higher return).
    """
    mu = pd.Series(mu)
    w_min = min_variance_portfolio(cov)
    r_min = float(mu.values @ w_min)
    rows = []
    for target in np.linspace(r_min, mu.max(), n_points):
        w = min_variance_for_return(mu, cov, target)
        ret, vol, _ = portfolio_stats(w, mu, cov)
        rows.append({"return": ret, "risk": vol, **dict(zip(mu.index, w))})
    return pd.DataFrame(rows)


def max_sharpe_portfolio(mu, cov, rf=0.0):
    """Exact maximum-Sharpe (tangency) portfolio, long-only.

    Uses the standard change of variables y = w / k: minimize y'Σy subject to
    (μ - rf)'y = 1, y >= 0, then rescale w = y / sum(y). This turns the
    non-convex Sharpe ratio into a convex problem.
    """
    excess = np.asarray(mu) - rf
    if (excess <= 0).all():
        raise ValueError("No asset beats the risk-free rate; max Sharpe is undefined.")
    y = cp.Variable(len(excess))
    cp.Problem(cp.Minimize(cp.quad_form(y, _cov_param(cov))),
               [excess @ y == 1, y >= 0]).solve()
    w = np.clip(y.value, 0, None)
    return w / w.sum()


# ---------------------------------------------------------------------------
# Risk parity
# ---------------------------------------------------------------------------

def risk_parity_portfolio(cov):
    """Weights where every asset contributes equally to portfolio variance."""
    cov = np.asarray(cov)
    n = len(cov)

    def objective(w):
        rc = risk_contributions(w, cov)
        # Scaled up so SLSQP has a meaningful gradient to follow.
        return np.sum((rc - rc.sum() / n) ** 2) * 1e6

    # Inverse volatility is a good starting guess.
    init = 1 / np.sqrt(np.diag(cov))
    init /= init.sum()

    result = minimize(
        objective,
        init,
        method="SLSQP",
        bounds=[(0.001, 1)] * n,  # small lower bound avoids edge issues
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1},
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    if not result.success:
        raise RuntimeError(f"Risk parity optimization failed: {result.message}")
    return result.x


# ---------------------------------------------------------------------------
# Backtesting
# ---------------------------------------------------------------------------

def backtest(returns, portfolios):
    """Daily returns for each strategy, rebalanced to fixed weights every day.

    ``portfolios`` maps a strategy name to a weight vector ordered like
    ``returns.columns``.
    """
    return pd.DataFrame({name: returns @ np.asarray(w) for name, w in portfolios.items()})


def performance_summary(daily_returns, rf=0.0):
    """Growth of $1, annualized return/volatility, Sharpe and max drawdown per strategy."""
    growth = (1 + daily_returns).cumprod()
    years = len(daily_returns) / TRADING_DAYS
    cagr = growth.iloc[-1] ** (1 / years) - 1
    vol = daily_returns.std() * np.sqrt(TRADING_DAYS)
    drawdown = growth / growth.cummax() - 1
    return pd.DataFrame({
        "Growth of $1": growth.iloc[-1],
        "Annual return (CAGR)": cagr,
        "Annual volatility": vol,
        "Sharpe": (cagr - rf) / vol,
        "Max drawdown": drawdown.min(),
    })
