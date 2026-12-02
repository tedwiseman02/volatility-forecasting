"""
Volatility forecasting, scored on what really happened
------------------------------------------------------
Question: which method best predicts the NEXT month's volatility of a stock?

Four forecasters compete on real prices:
  1. Last 21 days     - how bumpy was the last month?
  2. Last 1 year      - how bumpy was the last year?
  3. EWMA             - like (1) but recent days count more (RiskMetrics, lambda=0.94)
  4. GARCH(1,1)       - a model where volatility clusters and drifts back to normal

Each forecast is made using only past data, then compared with the volatility
that actually followed. Lower error = better forecaster.

Run:  python volatility_forecasting.py          (real data, needs yfinance + arch)
      python volatility_forecasting.py --demo   (fake data, testing only)
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arch import arch_model

TICKERS = ["AAPL", "TSLA", "AZN.L"]   # any Yahoo Finance tickers
START = "2012-01-01"
H = 21            # forecast horizon: next 21 trading days (about one month)
TRADING_DAYS = 252
TRAIN_DAYS = 1000  # first ~4 years: used only to fit GARCH. Scoring starts after.
LAMBDA = 0.94      # EWMA decay (RiskMetrics standard)


# ----------------------------------------------------------------------------
# 1. Data
# ----------------------------------------------------------------------------
def load_returns(tickers, start, demo=False):
    """Return {ticker: pandas Series of daily log returns}."""
    out = {}
    for i, t in enumerate(tickers):
        if demo:  # a made-up GARCH-like series so the code can be tested offline
            rng = np.random.default_rng(i)
            r, var = np.zeros(2600), 0.0002
            for k in range(2600):
                r[k] = np.sqrt(var) * rng.standard_normal()
                var = 0.000004 + 0.09 * r[k] ** 2 + 0.88 * var
            out[t] = pd.Series(r)
        else:
            import yfinance as yf
            px = yf.download(t, start=start, auto_adjust=True, progress=False)["Close"]
            out[t] = np.log(px.squeeze().dropna()).diff().dropna().reset_index(drop=True)
            print(f"  {t}: {len(out[t])} days downloaded")
    return out


# ----------------------------------------------------------------------------
# 2. The four forecasters. Each returns an annualised vol forecast for every day t,
#    using only returns up to and including day t.
# ----------------------------------------------------------------------------
def annualise(daily_var):
    return np.sqrt(daily_var * TRADING_DAYS)


def forecast_rolling(r: pd.Series, window: int) -> np.ndarray:
    return annualise(r.rolling(window).var().to_numpy())


def forecast_ewma(r: pd.Series) -> np.ndarray:
    var = np.full(len(r), np.nan)
    var[TRADING_DAYS] = r[:TRADING_DAYS].var()          # start from 1 year of data
    for t in range(TRADING_DAYS + 1, len(r)):
        var[t] = LAMBDA * var[t - 1] + (1 - LAMBDA) * r.iloc[t] ** 2
    return annualise(var)


def forecast_garch(r: pd.Series) -> np.ndarray:
    """Fit GARCH(1,1) on the training period only, then roll it forward."""
    fit = arch_model(r[:TRAIN_DAYS] * 100, vol="GARCH", p=1, q=1, mean="Zero").fit(disp="off")
    omega = fit.params["omega"] / 1e4                    # convert from %-squared to decimal
    alpha, beta = fit.params["alpha[1]"], fit.params["beta[1]"]
    long_run = omega / (1 - alpha - beta)                # the level vol drifts back to

    next_var = np.full(len(r), np.nan)                   # tomorrow's variance, given today
    s = long_run
    for t in range(len(r)):
        s = omega + alpha * r.iloc[t] ** 2 + beta * s
        next_var[t] = s

    # Average the expected variance over the next H days (it decays toward long_run)
    h = np.arange(H)
    decay = ((alpha + beta) ** h).mean()
    avg_var = long_run + decay * (next_var - long_run)
    return annualise(avg_var)


# ----------------------------------------------------------------------------
# 3. The "truth": volatility that actually happened over the next H days
# ----------------------------------------------------------------------------
def realised_next_month(r: pd.Series) -> np.ndarray:
    future_var = r.rolling(H).var().shift(-H)            # std of days t+1 ... t+H
    return annualise(future_var.to_numpy())


# ----------------------------------------------------------------------------
# 4. Score and plot
# ----------------------------------------------------------------------------
def main(demo=False):
    print("Loading prices...")
    returns = load_returns(TICKERS, START, demo)
    models = ["Last 21 days", "Last 1 year", "EWMA", "GARCH(1,1)"]

    results, forecasts = {}, {}
    print(f"\nOut-of-sample RMSE in volatility points (lower is better)\n")
    print(f"{'Ticker':8s}" + "".join(f"{m:>14s}" for m in models) + "   Best")
    for ticker, r in returns.items():
        f = {
            "Last 21 days": forecast_rolling(r, 21),
            "Last 1 year": forecast_rolling(r, TRADING_DAYS),
            "EWMA": forecast_ewma(r),
            "GARCH(1,1)": forecast_garch(r),
        }
        actual = realised_next_month(r)
        test = np.arange(len(r)) >= TRAIN_DAYS           # score only after the training period
        test &= ~np.isnan(actual)
        for m in models:
            test &= ~np.isnan(f[m])

        rmse = {m: np.sqrt(np.mean((f[m][test] - actual[test]) ** 2)) * 100 for m in models}
        results[ticker] = rmse
        forecasts[ticker] = (f, actual, test)
        best = min(rmse, key=rmse.get)
        print(f"{ticker:8s}" + "".join(f"{rmse[m]:>14.2f}" for m in models) + f"   {best}")

    # ------------------------------------------------------------------ plots
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
    colors = {"Last 21 days": "#e67e22", "Last 1 year": "#8e44ad",
              "EWMA": "#2471a3", "GARCH(1,1)": "#c0392b"}

    first = next(iter(forecasts))
    f, actual, test = forecasts[first]
    idx = np.where(test)[0][-750:]                       # last ~3 years of the test period
    ax[0].plot(idx, actual[idx] * 100, color="black", lw=2, label="What actually happened")
    for m in ("Last 1 year", "EWMA", "GARCH(1,1)"):
        ax[0].plot(idx, f[m][idx] * 100, color=colors[m], lw=1.2, alpha=0.9, label=m)
    ax[0].set(title=f"{first}: forecast vs actual next-month volatility",
              xlabel="Trading day", ylabel="Annualised volatility (%)")
    ax[0].legend(ncol=2)

    x = np.arange(len(results))
    for j, m in enumerate(models):
        ax[1].bar(x + (j - 1.5) * 0.2, [results[t][m] for t in results], 0.2,
                  color=colors[m], label=m)
    ax[1].set_xticks(x, list(results))
    ax[1].set(title="Forecast error by method (lower is better)", ylabel="RMSE (vol points)")
    ax[1].set_ylim(top=ax[1].get_ylim()[1] * 1.3)        # headroom so the legend can't cover bars
    ax[1].legend(ncol=2, loc="upper center")

    fig.suptitle("Which method best predicts next month's volatility?",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig("volatility_results.png", dpi=160)
    print("\nSaved volatility_results.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="use fake data (testing only)")
    main(parser.parse_args().demo)
