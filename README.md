# Volatility Forecasting: Which Method Best Predicts Next Month's Volatility?

My [delta-hedging project](https://github.com/tedwiseman02/delta-hedging) found that most of the profit or loss from hedging a short option came from one thing: how far realised volatility was from the volatility the option was priced at. This project asks the next question: how well can volatility be forecast, and which simple method does it best?

![Results](volatility_results.png)

## Method

Four forecasters compete on about 15 years of real daily prices (from 2012) for Apple, Tesla and AstraZeneca (AZN.L). Each forecast is made using only past data, then compared with the volatility that actually followed over the next 21 trading days (about one month).

| Forecaster | Idea |
|---|---|
| Last 21 days | How volatile was the last month? |
| Last 1 year | How volatile was the last year? |
| EWMA | Like the last month, but recent days count more (lambda = 0.94) |
| GARCH(1,1) | Volatility clusters, then drifts back to a long-run level |

- **Out-of-sample scoring.** GARCH is fitted on the first 1,000 trading days only (about four years). Every forecast is scored on the period after that, which the model never saw.
- **Metric.** Root mean squared error (RMSE) between forecast and realised annualised volatility, in volatility points. Lower is better.

## Results

RMSE in volatility points (lower is better):

| Stock | Last 21 days | Last 1 year | EWMA | GARCH(1,1) | Best |
|---|---|---|---|---|---|
| AAPL | 13.01 | 13.18 | 12.32 | **11.16** | GARCH(1,1) |
| TSLA | 22.17 | 21.67 | 20.15 | **18.45** | GARCH(1,1) |
| AZN.L | 11.42 | **9.02** | 10.44 | 9.21 | Last 1 year |

## Findings

- **GARCH(1,1) was best for Apple and Tesla.** It beat the next-best method (EWMA) by about 1.2 points on Apple and 1.7 on Tesla.
- **For AstraZeneca, the simple one-year average won,** narrowly ahead of GARCH (9.02 against 9.21). For a steadier stock, a long-run average is hard to beat.
- **No method wins everywhere,** and the differences between methods are modest compared with the size of the errors.
- **All forecasts are far from perfect.** Even the best is typically 9 to 18 volatility points away from what happened, because sudden volatility spikes, such as the 2020 crash inside the test period, are hard to anticipate.

## Limitations

- GARCH parameters are fitted once, on roughly 2012 to 2016, and then held fixed for about ten years. Refitting periodically would probably help it.
- Three stocks and one forecast horizon (21 days). I did not test statistical significance.
- Forecast targets overlap from day to day, so errors are not independent.
- Past volatility is only one input. Implied volatility from option prices, which free data does not provide, is likely a stronger predictor.

## Run it

```bash
pip install -r requirements.txt
python volatility_forecasting.py
```

Use `python volatility_forecasting.py --demo` to test the code on fake data without internet.

## Files

| File | What it does |
|---|---|
| `volatility_forecasting.py` | Downloads prices, builds the four forecasts, scores them, draws the chart |
| `requirements.txt` | Python libraries needed |
