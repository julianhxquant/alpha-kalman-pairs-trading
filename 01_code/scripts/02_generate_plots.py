"""Publication figures for the hedge, the innovation, and cumulative wealth.

Run from the repository root::

    python 01_code/scripts/02_generate_plots.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from core import fit_strategy  # noqa: E402
from core.data_loader import load_config, prepare_price_dataset, repo_root  # noqa: E402

NAVY = "#12355B"
BRICK = "#8B3A3A"
GREEN = "#2E6B4E"
GOLD = "#A86B24"
SHADE = "#D9E2EC"


def export_figures(
    dates: pd.DatetimeIndex,
    beta: np.ndarray,
    zscore: np.ndarray,
    gross_returns: np.ndarray,
    net_returns: np.ndarray,
    entry_z: float,
    exit_z: float,
    stop_loss_z: float,
    in_sample_end: str,
    out_of_sample_start: str,
    y_ticker: str,
    x_ticker: str,
    output_dir: Path,
) -> None:
    """Write the three research figures as PDF and PNG.

    Parameters
    ----------
    dates : pd.DatetimeIndex
        Bar dates.
    beta, zscore : np.ndarray
        Filtered hedge and standardized innovation.
    gross_returns, net_returns : np.ndarray
        Simple daily returns. Wealth is the cumulative product of ``1 + r``.
    entry_z, exit_z, stop_loss_z : float
        Horizontal guides on the innovation chart.
    in_sample_end : str
        Last in-sample calendar date. Wealth on the left panel uses only
        bars on or before this date, and restarts at one dollar.
    out_of_sample_start : str
        First out-of-sample calendar date. The shaded region on the hedge
        and innovation charts starts here. Wealth on the right panel uses
        only bars on or after this date, and restarts at one dollar.
    y_ticker, x_ticker : str
        Used in the titles.
    output_dir : Path
        ``02_output/figures``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    _apply_style()
    index = pd.DatetimeIndex(dates)
    pair = f"{y_ticker} / {x_ticker}"
    _save(
        _beta_figure(index, beta, out_of_sample_start, pair),
        output_dir / "dynamic_beta",
    )
    _save(
        _zscore_figure(
            index,
            zscore,
            entry_z,
            exit_z,
            stop_loss_z,
            out_of_sample_start,
            pair,
        ),
        output_dir / "standardized_spread",
    )
    _save(
        _pnl_figure(
            index,
            gross_returns,
            net_returns,
            in_sample_end,
            out_of_sample_start,
            pair,
        ),
        output_dir / "cumulative_pnl",
    )


def export_walk_forward_figures(
    dates: pd.DatetimeIndex,
    daily_net: np.ndarray,
    walk_forward_net: np.ndarray,
    grid: pd.DataFrame,
    in_sample_end: str,
    out_of_sample_start: str,
    output_dir: Path,
) -> None:
    """Write the daily-Kalman versus walk-forward wealth and the horizon grid.

    Parameters
    ----------
    dates : pd.DatetimeIndex
        Bar dates shared by both books.
    daily_net, walk_forward_net : np.ndarray
        Net simple returns of the daily Kalman book and the stitched book.
    grid : pd.DataFrame
        One row per refresh horizon, with in-sample and out-of-sample Sharpes.
    in_sample_end, out_of_sample_start : str
        Bounds used to restart each wealth panel at one dollar.
    output_dir : Path
        ``02_output/figures``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    _apply_style()
    index = pd.DatetimeIndex(dates)
    _save(
        _comparison_figure(index, daily_net, walk_forward_net, in_sample_end, out_of_sample_start),
        output_dir / "walk_forward_pnl",
    )
    _save(_grid_figure(grid), output_dir / "refit_grid")


def _comparison_figure(
    dates: pd.DatetimeIndex,
    daily_net: np.ndarray,
    walk_forward_net: np.ndarray,
    in_sample_end: str,
    out_of_sample_start: str,
) -> plt.Figure:
    """Net wealth of the daily Kalman and of the walk-forward, each sample restarted."""
    windows = (
        ("In sample", dates <= pd.Timestamp(in_sample_end)),
        ("Out of sample", dates >= pd.Timestamp(out_of_sample_start)),
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6), sharey=True)
    for ax, (title, mask) in zip(axes, windows):
        ax.plot(dates[mask], _wealth(daily_net[mask]), color=NAVY, lw=1.3, label="Daily Kalman")
        ax.plot(
            dates[mask],
            _wealth(walk_forward_net[mask]),
            color=BRICK,
            lw=1.3,
            label="Walk-forward",
        )
        ax.axhline(1.0, color="#9AA0A6", lw=0.6)
        ax.set_title(title)
        ax.set_xlabel("Date")
        _finish(ax, layout=False)
    axes[0].set_ylabel("Net wealth")
    fig.suptitle("Daily Kalman and walk-forward")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def _grid_figure(grid: pd.DataFrame) -> plt.Figure:
    """In-sample and out-of-sample net Sharpe by refresh horizon."""
    horizons = grid["refit_every_days"].to_numpy(dtype=float)
    in_sample = grid["in_sample_sharpe"].to_numpy(dtype=float)
    out_of_sample = grid["out_of_sample_sharpe"].to_numpy(dtype=float)
    positions = np.arange(horizons.shape[0], dtype=float)
    width = 0.38
    fig, ax = plt.subplots(figsize=(10.0, 4.4))
    ax.bar(positions - width / 2, in_sample, width=width, color=NAVY, label="In sample")
    ax.bar(positions + width / 2, out_of_sample, width=width, color=BRICK, label="Out of sample")
    ax.axhline(0.0, color="#9AA0A6", lw=0.6)
    ax.set_xticks(positions)
    ax.set_xticklabels([f"{int(item)}d" for item in horizons])
    ax.set_xlabel("Bars between hedge refreshes")
    ax.set_ylabel("Net Sharpe")
    ax.set_title("Refresh grid")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    return fig


def _beta_figure(
    dates: pd.DatetimeIndex,
    beta: np.ndarray,
    out_of_sample_start: str,
    pair: str,
) -> plt.Figure:
    """Time-varying hedge ratio."""
    fig, ax = plt.subplots(figsize=(10.0, 4.6))
    _shade(ax, dates, out_of_sample_start)
    ax.plot(dates, beta, color=NAVY, lw=1.15, label=r"Filtered $\beta_t$")
    ax.set_title(f"{pair} dynamic hedge ratio")
    ax.set_ylabel(r"$\beta_t$")
    ax.set_xlabel("Date")
    _finish(ax)
    return fig


def _zscore_figure(
    dates: pd.DatetimeIndex,
    zscore: np.ndarray,
    entry_z: float,
    exit_z: float,
    stop_loss_z: float,
    out_of_sample_start: str,
    pair: str,
) -> plt.Figure:
    """Standardized innovation with entry, exit, and stop bands."""
    fig, ax = plt.subplots(figsize=(10.0, 4.6))
    _shade(ax, dates, out_of_sample_start)
    ax.plot(dates, zscore, color=NAVY, lw=0.8, label=r"$z_t$")
    ax.axhline(entry_z, color=BRICK, ls="--", lw=0.9, label=fr"Entry $\pm${entry_z:g}")
    ax.axhline(-entry_z, color=BRICK, ls="--", lw=0.9)
    ax.axhline(exit_z, color=GREEN, ls=":", lw=1.0, label=fr"Exit $\pm${exit_z:g}")
    ax.axhline(-exit_z, color=GREEN, ls=":", lw=1.0)
    ax.axhline(stop_loss_z, color=GOLD, ls="-.", lw=0.9, label=fr"Stop $\pm${stop_loss_z:g}")
    ax.axhline(-stop_loss_z, color=GOLD, ls="-.", lw=0.9)
    ax.axhline(0.0, color="#9AA0A6", lw=0.6)
    ax.set_title(f"{pair} standardized Kalman innovation")
    ax.set_ylabel(r"$z_t = e_t / \sqrt{Q_t}$")
    ax.set_xlabel("Date")
    _finish(ax, loc="upper right")
    return fig


def _pnl_figure(
    dates: pd.DatetimeIndex,
    gross_returns: np.ndarray,
    net_returns: np.ndarray,
    in_sample_end: str,
    out_of_sample_start: str,
    pair: str,
) -> plt.Figure:
    """Growth of one dollar in each sample, gross and net of costs.

    Each panel compounds only the simple returns of that window, so the
    out-of-sample path starts again at one dollar instead of inheriting
    the in-sample level.
    """
    windows = (
        ("In sample", dates <= pd.Timestamp(in_sample_end)),
        ("Out of sample", dates >= pd.Timestamp(out_of_sample_start)),
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6), sharey=True)
    for ax, (title, mask) in zip(axes, windows):
        if not np.any(mask):
            raise ValueError(f"{title} contains no bars.")
        gross_wealth = _wealth(gross_returns[mask])
        net_wealth = _wealth(net_returns[mask])
        ax.plot(dates[mask], gross_wealth, color="#7A7A7A", lw=1.2, label="Gross")
        ax.plot(dates[mask], net_wealth, color=NAVY, lw=1.3, label="Net of costs")
        ax.axhline(1.0, color="#9AA0A6", lw=0.6)
        span = float(
            max(gross_wealth.max(), net_wealth.max())
            - min(gross_wealth.min(), net_wealth.min())
        )
        if span < 1e-8:
            ax.set_ylim(0.95, 1.05)
        ax.set_title(title)
        ax.set_xlabel("Date")
        _finish(ax, layout=False)
    axes[0].set_ylabel("Wealth")
    fig.suptitle(f"{pair} growth of $1")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def _wealth(simple_returns: np.ndarray) -> np.ndarray:
    """Close-of-bar growth of one dollar from a window of simple returns."""
    return np.cumprod(1.0 + np.asarray(simple_returns, dtype=np.float64))


def _shade(ax: plt.Axes, dates: pd.DatetimeIndex, out_of_sample_start: str) -> None:
    """Mark the out-of-sample window."""
    start = pd.Timestamp(out_of_sample_start)
    if dates.shape[0] == 0 or start > dates[-1] or start < dates[0]:
        return
    ax.axvspan(start, dates[-1], color=SHADE, alpha=0.85, zorder=0, label="Out of sample")


def _finish(ax: plt.Axes, loc: str = "best", layout: bool = True) -> None:
    """Year ticks and a legend. Layout is optional so a figure title can be set first."""
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.legend(frameon=False, ncol=2, loc=loc)
    if layout:
        ax.figure.tight_layout()


def _save(fig: plt.Figure, stem: Path) -> None:
    """Write PDF and 300 dpi PNG, then close the figure."""
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.12)
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def _apply_style() -> None:
    """Serif, sparse spines, and editable PDF text."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.fontsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main() -> None:
    """Refit the strategy and write the three figures."""
    config = load_config()
    dataset = prepare_price_dataset(config)
    fit = fit_strategy(dataset, config)
    export_figures(
        dates=fit.backtest.dates,
        beta=fit.kalman.beta,
        zscore=fit.kalman.zscore,
        gross_returns=fit.backtest.gross_returns,
        net_returns=fit.backtest.net_returns,
        entry_z=config.entry_z,
        exit_z=config.exit_z,
        stop_loss_z=config.stop_loss_z,
        in_sample_end=config.in_sample_end,
        out_of_sample_start=config.out_of_sample_start,
        y_ticker=config.y_ticker,
        x_ticker=config.x_ticker,
        output_dir=repo_root() / "02_output" / "figures",
    )


if __name__ == "__main__":
    main()
