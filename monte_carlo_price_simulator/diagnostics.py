"""Estimation precision, return tests and VaR backtest."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from monte_carlo_price_simulator.gbm import TRADING_DAYS_PER_YEAR, GBMParams

LONG_WINDOW = 504   # about 2 years of trading days
SHORT_WINDOW = 21   # about 1 month of trading days


def log_returns(prices: pd.Series) -> pd.Series:
    return np.log(prices).diff().dropna()


def rolling_stats(prices: pd.Series, window: int) -> pd.DataFrame:
    """Rolling mean and volatility of log returns, annualised."""
    returns = log_returns(prices)
    return pd.DataFrame({
        "mean": returns.rolling(window).mean() * TRADING_DAYS_PER_YEAR,
        "vol": returns.rolling(window).std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR),
    })


@dataclass(frozen=True)
class Precision:
    """Standard errors of the annualised parameters estimated from ``n`` returns."""

    n: int
    annual_mu: float
    annual_sigma: float
    se_mu: float
    se_sigma: float

    @property
    def mu_interval(self) -> tuple[float, float]:
        return self.annual_mu - 1.96 * self.se_mu, self.annual_mu + 1.96 * self.se_mu

    @property
    def sigma_interval(self) -> tuple[float, float]:
        return self.annual_sigma - 1.96 * self.se_sigma, self.annual_sigma + 1.96 * self.se_sigma


def precision(params: GBMParams, n_returns: int) -> Precision:
    sigma_a = params.annual_sigma
    # mean: sigma / sqrt(years of data); std dev: sigma / sqrt(2 (n - 1))
    se_mu = sigma_a / np.sqrt(n_returns / TRADING_DAYS_PER_YEAR)
    se_sigma = sigma_a / np.sqrt(2 * (n_returns - 1))
    return Precision(n_returns, params.annual_mu, sigma_a, float(se_mu), float(se_sigma))


@dataclass(frozen=True)
class ReturnTests:
    n: int
    skew: float
    excess_kurtosis: float
    jarque_bera_p: float
    ljung_box_returns_p: float
    ljung_box_squared_p: float


def ljung_box_p(series: np.ndarray, lags: int = 10) -> float:
    x = np.asarray(series, dtype=float)
    x = x - x.mean()
    n = len(x)
    denom = float(np.sum(x**2))
    acf = np.array([np.sum(x[k:] * x[:-k]) / denom for k in range(1, lags + 1)])
    q = n * (n + 2) * np.sum(acf**2 / (n - np.arange(1, lags + 1)))
    return float(stats.chi2.sf(q, df=lags))


def test_returns(returns: pd.Series, lags: int = 10) -> ReturnTests:
    r = returns.to_numpy()
    return ReturnTests(
        n=len(r),
        skew=float(stats.skew(r)),
        excess_kurtosis=float(stats.kurtosis(r)),
        jarque_bera_p=float(stats.jarque_bera(r).pvalue),
        ljung_box_returns_p=ljung_box_p(r, lags),
        ljung_box_squared_p=ljung_box_p(r**2, lags),
    )


@dataclass(frozen=True)
class BacktestResult:
    window: int
    horizon: int
    observations: int
    breaches: int
    expected_rate: float
    kupiec_p: float

    @property
    def observed_rate(self) -> float:
        return self.breaches / self.observations if self.observations else float("nan")


def _kupiec_p(breaches: int, n: int, p: float) -> float:
    if n == 0:
        return float("nan")
    rate = breaches / n

    def loglik(q: float) -> float:
        # 0 * log(0) is 0 here
        out = 0.0
        if n - breaches:
            out += (n - breaches) * np.log(1 - q)
        if breaches:
            out += breaches * np.log(q)
        return out

    lr = -2 * (loglik(p) - loglik(rate))
    return float(stats.chi2.sf(max(lr, 0.0), df=1))


def backtest_var(
    prices: pd.Series,
    window: int,
    horizon: int,
    confidence: float,
    zero_drift: bool = False,
) -> BacktestResult:
    """Backtest of the GBM VaR, recalibrated at each date on the last ``window`` returns.

    The VaR is the closed form of the simulated distribution. Periods of ``horizon``
    days do not overlap, so breaches stay roughly independent.
    """
    returns = log_returns(prices).to_numpy()
    z = stats.norm.ppf(1 - confidence)
    breaches = n = 0

    for t in range(window, len(returns) - horizon + 1, horizon):
        past = returns[t - window:t]
        sigma = past.std(ddof=1)
        drift = -0.5 * sigma**2 if zero_drift else past.mean()
        var_pct = 1 - np.exp(drift * horizon + sigma * np.sqrt(horizon) * z)
        realized_loss = 1 - np.exp(returns[t:t + horizon].sum())
        breaches += int(realized_loss > var_pct)
        n += 1

    expected = 1 - confidence
    return BacktestResult(window, horizon, n, breaches, expected, _kupiec_p(breaches, n, expected))
