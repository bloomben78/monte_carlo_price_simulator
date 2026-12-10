"""Short Markdown report: parameters, risk figures, checks and how to read them."""

from __future__ import annotations

import pandas as pd

from monte_carlo_price_simulator.diagnostics import BacktestResult, Precision, ReturnTests
from monte_carlo_price_simulator.gbm import GBMParams
from monte_carlo_price_simulator.risk import RiskSummary


def _pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}%"


def _range(interval: tuple[float, float], digits: int = 1) -> str:
    return f"{_pct(interval[0], digits)} to {_pct(interval[1], digits)}"


def _adj(name: str) -> str:
    """'2 years' -> '2-year', '21 days' -> '21-day' (for use before a noun)."""
    return name.replace(" years", "-year").replace(" days", "-day")


def _verdict(bt: BacktestResult) -> str:
    if bt.kupiec_p >= 0.05:
        return "OK"
    return "too many breaches" if bt.observed_rate > bt.expected_rate else "too few breaches"


def build_report(
    label: str,
    prices: pd.Series,
    horizon: int,
    confidence: float,
    zero_drift: bool,
    names: tuple[str, str],
    params: tuple[GBMParams, GBMParams],
    precisions: tuple[Precision, Precision],
    summaries: tuple[RiskSummary, RiskSummary],
    tests: ReturnTests,
    backtests: list[BacktestResult],
) -> str:
    long_name, short_name = names
    long_p, short_p = precisions
    a, b = summaries
    conf = f"{confidence:.0%}"
    lines: list[str] = []
    add = lines.append

    add(f"# {label}: {horizon}-day risk (GBM Monte Carlo)\n")
    add(f"Data: {prices.index[0]:%Y-%m-%d} to {prices.index[-1]:%Y-%m-%d} ({len(prices)} days). "
        f"Last price {prices.iloc[-1]:,.2f}. {a.paths:,} paths, "
        f"{'drift set to zero' if zero_drift else 'drift estimated from the window'}.\n")

    add("## Parameters\n")
    add(f"| | {long_name} | {short_name} |")
    add("|---|---|---|")
    add(f"| Volatility (annualised) | {_pct(params[0].annual_sigma)} | {_pct(params[1].annual_sigma)} |")
    add(f"| Volatility, 95% CI | {_range(long_p.sigma_interval)} | {_range(short_p.sigma_interval)} |")
    add(f"| Historical drift, 95% CI | {_range(long_p.mu_interval, 0)} | {_range(short_p.mu_interval, 0)} |")
    add(f"| Drift used | {_pct(params[0].annual_mu)} | {_pct(params[1].annual_mu)} |")
    add("")

    add(f"## Risk over {horizon} days\n")
    add(f"| | {long_name} | {short_name} |")
    add("|---|---|---|")
    add(f"| Median price | {a.p50:,.2f} | {b.p50:,.2f} |")
    add(f"| 5%-95% range | {a.p05:,.2f} to {a.p95:,.2f} | {b.p05:,.2f} to {b.p95:,.2f} |")
    add(f"| VaR {conf} | {a.var:,.2f} ({_pct(a.var_pct)}) | {b.var:,.2f} ({_pct(b.var_pct)}) |")
    add(f"| Expected Shortfall {conf} | {a.expected_shortfall:,.2f} ({_pct(a.es_pct)}) | "
        f"{b.expected_shortfall:,.2f} ({_pct(b.es_pct)}) |")
    if a.target is not None:
        add(f"| P(price above {a.target:,.2f}) | {_pct(a.prob_above_target)} | {_pct(b.prob_above_target)} |")
    add("")
    add(f"VaR is the loss per share that {_pct(confidence, 0)} of scenarios do not exceed. "
        f"Expected Shortfall is the average loss in the worst {_pct(1 - confidence, 0)}.\n")

    add(f"## Does the model fit the data? ({long_name} returns)\n")
    normal = "rejected" if tests.jarque_bera_p < 0.05 else "not rejected"
    cluster = "present" if tests.ljung_box_squared_p < 0.05 else "not detected"
    add(f"- Normal returns: {normal} (excess kurtosis {tests.excess_kurtosis:.1f})")
    add(f"- Volatility clustering: {cluster}\n")
    add(f"Backtest of the {conf} VaR, recalibrated daily:\n")
    add("| Window | Horizon | Breaches | Observed vs expected | Result |")
    add("|---|---|---|---|---|")
    for bt in backtests:
        add(f"| {bt.window} days | {bt.horizon} d | {bt.breaches} / {bt.observations} | "
            f"{_pct(bt.observed_rate)} vs {_pct(bt.expected_rate)} | {_verdict(bt)} |")
    add("")

    add("## How to read it\n")
    for text in _reading(tests, precisions, summaries, backtests, names, zero_drift, conf):
        add(f"- {text}")
    add("")
    return "\n".join(lines)


def _reading(tests, precisions, summaries, backtests, names, zero_drift, conf) -> list[str]:
    long_name, short_name = names
    long_adj, short_adj = _adj(long_name), _adj(short_name)
    long_p, short_p = precisions
    a, b = summaries
    out = []

    # backtest first: it is the direct test of the VaR
    weak = [bt for bt in backtests if bt.kupiec_p < 0.05]
    if not weak:
        out.append(f"The backtest does not reject the {conf} VaR for either window, so that level is "
                   "acceptable. Expected Shortfall is not backtested.")
    else:
        for bt in weak:
            side = ("understates risk" if bt.observed_rate > bt.expected_rate
                    else "is too conservative")
            out.append(f"The VaR {side} with a {bt.window}-day window at a {bt.horizon}-day horizon "
                       f"({_pct(bt.observed_rate)} breaches vs {_pct(bt.expected_rate)}).")
    horizon_runs = [bt.observations for bt in backtests if bt.horizon > 1]
    if horizon_runs and min(horizon_runs) < 100:
        out.append(f"The multi-day backtests use only {min(horizon_runs)} to {max(horizon_runs)} "
                   "non-overlapping periods, so they have little power. The daily ones are more reliable.")

    if tests.jarque_bera_p < 0.05:
        out.append(f"Returns have fat tails (excess kurtosis {tests.excess_kurtosis:.1f}). Moves far "
                   "beyond the VaR are more likely than a normal model says, so treat Expected "
                   "Shortfall and any 99% figure as optimistic.")
    if tests.ljung_box_squared_p < 0.05:
        out.append("Volatility is not constant: large moves come in clusters. The VaR is too low when "
                   "a calm period turns turbulent, and too high in the opposite case.")

    rel_long = 1.96 * long_p.se_sigma / long_p.annual_sigma
    rel_short = 1.96 * short_p.se_sigma / short_p.annual_sigma
    trend = ("Recent volatility is above its long-run level, so current risk may exceed the baseline."
             if b.var_pct > a.var_pct else
             "Recent volatility is below its long-run level, so the longer window is the more cautious figure.")
    out.append(f"VaR is {_pct(a.var_pct)} on {long_name} and {_pct(b.var_pct)} on {short_name}. "
               f"The {short_adj} volatility is uncertain by +/-{_pct(rel_short, 0)} against "
               f"+/-{_pct(rel_long, 0)}, so use the {long_adj} window as the baseline. {trend}")

    low, high = long_p.mu_interval
    if zero_drift:
        if low < 0 < high:
            out.append(f"The {long_adj} historical drift is not distinguishable from zero "
                       f"(95% CI {_range(long_p.mu_interval, 0)}), which supports setting it to zero.")
        else:
            out.append(f"The {long_adj} historical drift is significantly different from zero "
                       f"(95% CI {_range(long_p.mu_interval, 0)}) but the simulation ignores it.")
    else:
        out.append(f"The drift is mostly noise (95% CI {_range(long_p.mu_interval, 0)} on the {long_adj} window). "
                   "For risk work, --zero-drift is the cautious choice.")

    out.append("Not modelled: jumps (earnings, news), overnight gaps and changes in volatility "
               "during the horizon.")
    return out
