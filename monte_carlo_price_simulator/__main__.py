"""Entry point: python -m monte_carlo_price_simulator --ticker AAPL --zero-drift"""

from __future__ import annotations

import argparse
from pathlib import Path

from monte_carlo_price_simulator.charts import save_fan_chart, save_terminal_histogram
from monte_carlo_price_simulator.dashboard import save_calibration_chart, save_history_chart
from monte_carlo_price_simulator.data import load_prices
from monte_carlo_price_simulator.diagnostics import (
    LONG_WINDOW, SHORT_WINDOW, backtest_var, log_returns, precision, rolling_stats, test_returns,
)
from monte_carlo_price_simulator.gbm import (
    GBMParams, SimulationConfig, estimate_parameters, simulate_paths,
)
from monte_carlo_price_simulator.report import build_report
from monte_carlo_price_simulator.risk import summarize


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GBM Monte Carlo simulation and risk measures")
    p.add_argument("--csv", type=Path, help="price file (columns: date, close)")
    p.add_argument("--ticker", help="Yahoo Finance ticker, used when no CSV is given")
    p.add_argument("--label", help="name shown on the charts")
    p.add_argument("--years", type=float, default=5, help="years of history to download")
    p.add_argument("--days", type=int, default=21, help="simulation horizon in trading days")
    p.add_argument("--paths", type=int, default=20_000)
    p.add_argument("--confidence", type=float, default=0.95)
    p.add_argument("--target", type=float, help="optional target price")
    p.add_argument("--zero-drift", action="store_true", help="set the expected return to zero")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path("output"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    prices = load_prices(args.csv, args.ticker, args.years)
    label = args.label or args.ticker or (args.csv.stem if args.csv else "Asset")

    if len(prices) < LONG_WINDOW + 2:
        raise SystemExit(f"need at least {LONG_WINDOW + 2} prices, got {len(prices)}")

    long_name, short_name = "2 years", f"{SHORT_WINDOW} days"
    windows = (LONG_WINDOW, SHORT_WINDOW)

    # estimate on both windows; the last price is the simulation start
    estimates = [estimate_parameters(prices.iloc[-(w + 1):]) for w in windows]
    # precision is always measured on the historical estimate, even if the drift is zeroed
    precisions = [precision(e, w) for e, w in zip(estimates, windows)]
    params = [GBMParams(e.s0, 0.0, e.sigma) for e in estimates] if args.zero_drift else estimates

    config = SimulationConfig(days=args.days, paths=args.paths, seed=args.seed)
    paths = [simulate_paths(p, config) for p in params]
    summaries = [summarize(x, args.confidence, args.target) for x in paths]

    tests = test_returns(log_returns(prices).iloc[-LONG_WINDOW:])
    backtests = [
        backtest_var(prices, window, horizon, args.confidence, args.zero_drift)
        for window in windows
        for horizon in (1, args.days)
    ]

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    save_history_chart(prices, rolling_stats(prices, SHORT_WINDOW), rolling_stats(prices, LONG_WINDOW),
                       out / "1_history.png", label, short_name, long_name)
    save_calibration_chart(precisions[0], precisions[1], paths[0], paths[1], summaries[0], summaries[1],
                           out / "2_estimate_comparison.png", label, long_name, short_name)
    save_fan_chart(paths[0], summaries[0], out / "3_paths.png", f"{label} ({long_name})",
                   history=prices)
    save_terminal_histogram(paths[0], summaries[0], out / "4_var_es.png", f"{label} ({long_name})")

    report = build_report(label, prices, args.days, args.confidence, args.zero_drift,
                          (long_name, short_name), tuple(params), tuple(precisions),
                          tuple(summaries), tests, backtests)
    (out / "report.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"Files written to {out.resolve()}")


if __name__ == "__main__":
    main()
