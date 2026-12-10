# Monte Carlo Price Simulator

Short-horizon price risk for a single stock, using a geometric Brownian motion (GBM) Monte Carlo simulation. It estimates the model on two windows (2 years and 21 days), simulates 20,000 price paths for each, computes Value at Risk (VaR) and Expected Shortfall (ES), and checks whether the model is actually consistent with the data.

The point is not only to produce a VaR number, but to show how far it can be trusted.

## What it does

1. Downloads prices (Yahoo Finance) or reads a CSV file.
2. Estimates drift and volatility on a **2-year** and a **21-day** window, with 95% confidence intervals.
3. Simulates GBM paths (vectorised, no Python loop) and computes median, 5%-95% range, VaR and ES at the chosen horizon.
4. Tests the model: normality of returns, volatility clustering, and a daily **backtest of the VaR** (Kupiec test).
5. Writes four charts and a short Markdown report that explains the results and their limits.

## Quick start

```
git clone https://github.com/bloomben78/monte_carlo_price_simulator.git
cd monte_carlo_price_simulator
python -m venv .venv
.venv\Scripts\activate          # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m monte_carlo_price_simulator --ticker AAPL --zero-drift
```

Run it from the repository root, not from inside the package folder.

With your own prices:

```
python -m monte_carlo_price_simulator --csv prices.csv --label MYSTOCK --zero-drift
```

The CSV needs a `Date` column and a `Close` (or `Adj Close`) column. At least 506 daily prices are required.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--ticker` | | Yahoo Finance ticker, used when no CSV is given |
| `--csv` | | Price file (date, close) |
| `--label` | ticker | Name shown on the charts |
| `--days` | 21 | Simulation horizon, in trading days |
| `--paths` | 20000 | Number of simulated paths per calibration |
| `--confidence` | 0.95 | VaR and ES confidence level |
| `--zero-drift` | off | Set the expected return to zero (recommended for risk work) |
| `--target` | | Optional price target, adds P(price above target) |
| `--years` | 5 | Years of history downloaded |
| `--seed` | 42 | Random seed, so results are reproducible |
| `--out` | `output` | Output folder |

## Example output (AAPL, run on 9 December 2026, zero drift)

| | 2 years | 21 days |
|---|---|---|
| Volatility (annualised) | 28.8% | 17.2% |
| Volatility, 95% CI | 27.1% to 30.6% | 11.9% to 22.5% |
| VaR 95%, 21 days | 46.05 (13.1%) | 27.93 (7.9%) |
| Expected Shortfall 95% | 56.06 (15.9%) | 34.32 (9.7%) |

Backtest of the 95% VaR (recalibrated daily, Kupiec test):

| Window | Horizon | Breaches | Observed vs expected | Result |
|---|---|---|---|---|
| 504 days | 1 d | 35 / 749 | 4.7% vs 5.0% | OK |
| 504 days | 21 d | 1 / 35 | 2.9% vs 5.0% | OK |
| 21 days | 1 d | 62 / 1232 | 5.0% vs 5.0% | OK |
| 21 days | 21 d | 5 / 58 | 8.6% vs 5.0% | OK |

![Price history with rolling mean and volatility](docs/1_history.png)
![2-year estimate against 21-day estimate](docs/2_estimate_comparison.png)
![Simulated paths](docs/3_paths.png)
![Terminal price distribution with VaR and ES](docs/4_var_es.png)

## Method

Daily log returns are assumed normal. With daily drift `mu` and volatility `sigma`, each day the price is multiplied by

```
exp( (mu - sigma^2 / 2) + sigma * Z ),   Z ~ N(0, 1)
```

- `sigma` is the sample standard deviation of daily log returns.
- `mu` is the arithmetic drift, estimated from the mean log return plus `sigma^2 / 2`, or set to zero with `--zero-drift`.
- VaR is the loss per share that the chosen share of scenarios does not exceed. ES is the average loss in the scenarios beyond the VaR.
- The backtest recalibrates the VaR every day on the window, compares it with the loss actually observed afterwards, and tests the breach rate with the Kupiec likelihood-ratio test. Multi-day periods do not overlap.

## How to read the results

- Drift is almost impossible to estimate from a few years of prices (its 95% interval spans tens of percent per year). For risk work, use `--zero-drift`.
- The 21-day volatility is much less precise than the 2-year one (about +/-31% against +/-6%), so the 2-year window is the baseline. A large gap between the two is a signal that the market regime has changed.
- The 95% VaR passes the backtest on this example. Expected Shortfall is not backtested, and the returns have fat tails (excess kurtosis around 10), so ES and any 99% figure should be treated as optimistic.

## Limitations

- Constant volatility: the data show volatility clustering, which a GBM cannot reproduce.
- Normal returns: extreme moves are more likely than the model assumes.
- No jumps (earnings, news) and no overnight gaps.
- Multi-day backtests rest on few independent periods, so their statistical power is low.
- Single asset only. No portfolio, no correlation.

A natural next step would be a dynamic volatility model (EWMA or GARCH) or a filtered historical simulation.

## Project structure

```
monte_carlo_price_simulator/
    gbm.py          parameter estimation and path simulation
    risk.py         VaR, Expected Shortfall, percentile bands
    diagnostics.py  rolling statistics, return tests, VaR backtest
    data.py         CSV and Yahoo Finance loading
    charts.py       fan chart and terminal-price histogram
    dashboard.py    history chart and calibration comparison chart
    report.py       Markdown report
    __main__.py     command-line entry point
```

## Disclaimer

This is an educational project. It is not investment advice.
