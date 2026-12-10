"""Two analysis charts: rolling history and comparison of the two calibrations."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

from monte_carlo_price_simulator.charts import (  # noqa: E402
    BLUE, INK, INK_SECONDARY, ORANGE, PRICE_FORMAT, STYLE,
)
from monte_carlo_price_simulator.diagnostics import Precision  # noqa: E402
from monte_carlo_price_simulator.risk import RiskSummary  # noqa: E402


def save_history_chart(
    prices: pd.Series,
    short_roll: pd.DataFrame,
    long_roll: pd.DataFrame,
    output: Path,
    label: str,
    short_name: str,
    long_name: str,
) -> Path:
    with plt.rc_context(STYLE):
        fig, (ax1, ax2, ax3) = plt.subplots(
            3, 1, figsize=(11, 9), dpi=110, sharex=True,
            gridspec_kw={"height_ratios": [2.2, 1, 1]},
        )

        ax1.plot(prices.index, prices.to_numpy(), color=INK, linewidth=1.4)
        ax1.set_title(f"{label}: price history")
        ax1.set_ylabel("Price")
        ax1.yaxis.set_major_formatter(PRICE_FORMAT)

        for ax, column, ylabel in (
            (ax2, "mean", "Mean return\n(annualised)"),
            (ax3, "vol", "Volatility\n(annualised)"),
        ):
            ax.plot(short_roll.index, short_roll[column], color=ORANGE, linewidth=0.9,
                    label=short_name)
            ax.plot(long_roll.index, long_roll[column], color=BLUE, linewidth=1.8,
                    label=long_name)
            ax.set_ylabel(ylabel)
            ax.yaxis.set_major_formatter(PercentFormatter(1.0))
            ax.legend(loc="upper left", ncols=2)
        ax2.axhline(0, color=INK_SECONDARY, linewidth=0.8)
        ax3.set_ylim(bottom=0)

        fig.tight_layout()
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output)
        plt.close(fig)
    return output


def _interval_panel(ax, values, errors, title, labels) -> None:
    x = np.arange(len(values))
    ax.errorbar(x, values, yerr=1.96 * np.asarray(errors), fmt="o", color=INK,
                ecolor=BLUE, elinewidth=3, capsize=6, markersize=7)
    ax.set_xticks(x, labels)
    ax.set_xlim(-0.6, len(values) - 0.4)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title(title, fontsize=12)


def save_calibration_chart(
    long_precision: Precision,
    short_precision: Precision,
    long_paths: np.ndarray,
    short_paths: np.ndarray,
    long_summary: RiskSummary,
    short_summary: RiskSummary,
    output: Path,
    label: str,
    long_name: str,
    short_name: str,
) -> Path:
    names = [long_name, short_name]
    with plt.rc_context(STYLE):
        fig, (ax1, ax2, ax3) = plt.subplots(
            1, 3, figsize=(14, 5), dpi=110, gridspec_kw={"width_ratios": [1, 1, 1.6]}
        )

        _interval_panel(ax1, [long_precision.annual_sigma, short_precision.annual_sigma],
                        [long_precision.se_sigma, short_precision.se_sigma],
                        "Volatility, annualised (95% CI)", names)
        ax1.set_ylim(bottom=0)

        _interval_panel(ax2, [long_precision.annual_mu, short_precision.annual_mu],
                        [long_precision.se_mu, short_precision.se_mu],
                        "Historical drift, annualised (95% CI)", names)
        ax2.axhline(0, color=INK_SECONDARY, linewidth=0.8)

        both = np.concatenate([long_paths[-1], short_paths[-1]])
        bins = np.linspace(np.percentile(both, 0.5), np.percentile(both, 99.5), 70)
        for terminal, summary, color, name in (
            (long_paths[-1], long_summary, BLUE, long_name),
            (short_paths[-1], short_summary, ORANGE, short_name),
        ):
            ax3.hist(terminal, bins=bins, density=True, histtype="step", color=color,
                     linewidth=1.8, label=f"{name}: VaR {summary.var_pct:.1%}")
            ax3.axvline(summary.s0 - summary.var, color=color, linestyle=(0, (4, 3)), linewidth=1.2)
        ax3.axvline(long_summary.s0, color=INK_SECONDARY, linewidth=1)
        ax3.set_title(f"Price after {long_summary.days} trading days", fontsize=12)
        ax3.set_xlabel("Terminal price (dashed: VaR level)")
        ax3.set_yticks([])
        ax3.set_ylim(top=ax3.get_ylim()[1] * 1.3)
        ax3.xaxis.set_major_formatter(PRICE_FORMAT)
        ax3.legend(loc="upper left")

        fig.suptitle(f"{label}: {long_name} estimate vs {short_name} estimate",
                     x=0.01, ha="left", fontsize=14, fontweight="bold", color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output)
        plt.close(fig)
    return output
