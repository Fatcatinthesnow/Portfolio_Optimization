"""Command-line summary: optimal weights and out-of-sample backtest results.

Run with:  python main.py
"""

import numpy as np
import pandas as pd

import portfolio as pf

TICKERS = ["AAPL", "BND", "GOOGL", "MSFT", "SPY"]
START, END = "2021-08-14", "2026-08-14"
TRAIN_END = "2023-12-31"
RF = 0.04


def fit_weights(returns):
    mu, cov = pf.annualize(returns)
    return pd.DataFrame({
        "Min Variance": pf.min_variance_portfolio(cov),
        "Max Sharpe": pf.max_sharpe_portfolio(mu, cov, rf=RF),
        "Risk Parity": pf.risk_parity_portfolio(cov),
        "Equal Weight": np.ones(len(TICKERS)) / len(TICKERS),
    }, index=TICKERS)


def main():
    pd.set_option("display.float_format", "{:.4f}".format)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    returns = pf.to_returns(pf.load_prices(TICKERS, START, END, cache_path="data/prices.csv"))

    print("Weights fit on full period:")
    print(fit_weights(returns), "\n")

    train = returns.loc[:TRAIN_END]
    test = returns.loc[TRAIN_END:].iloc[1:]
    weights = fit_weights(train)
    results = pf.performance_summary(pf.backtest(test, weights.to_dict(orient="series")), RF)

    print(f"Out-of-sample backtest (fit through {TRAIN_END}, tested "
          f"{test.index[0].date()} to {test.index[-1].date()}):")
    print(results)


if __name__ == "__main__":
    main()
