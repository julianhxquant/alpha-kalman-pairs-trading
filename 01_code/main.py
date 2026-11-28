"""End-to-end Kalman pairs study.

Run from the repository root::

    python 01_code/main.py

The pipeline downloads adjusted closes, runs in-sample cointegration, filters
the hedge causally through the full window, backtests the lagged signal, and
writes tables and figures under ``02_output``.
"""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

from core import StrategyFit, configure_logging, fit_strategy
from core.cointegration import run_cointegration_analysis
from core.data_loader import ProjectConfig, load_config, prepare_price_dataset, repo_root
from core.metrics import build_performance_table, compute_metrics
from core.walk_forward import WalkForwardResult, run_walk_forward

LOGGER = logging.getLogger("pairs")


def main() -> None:
    """Run data, validation, filtering, backtest, tables, and figures."""
    configure_logging()
    config = load_config()
    dataset = prepare_price_dataset(config)
    LOGGER.info(
        "Prices %s to %s (%d bars). In-sample %d, out-of-sample %d.",
        dataset.prices.index.min().date(),
        dataset.prices.index.max().date(),
        len(dataset.prices),
        len(dataset.in_sample_prices),
        len(dataset.out_of_sample_prices),
    )
    report = run_cointegration_analysis(
        dataset.in_sample_log_prices[config.y_ticker].to_numpy(dtype=np.float64),
        dataset.in_sample_log_prices[config.x_ticker].to_numpy(dtype=np.float64),
        y_name=config.y_ticker,
        x_name=config.x_ticker,
        adf_regression=config.adf_regression,
        adf_autolag=config.adf_autolag,
        johansen_det_order=config.johansen_det_order,
        johansen_k_ar_diff=config.johansen_k_ar_diff,
        significance=config.significance,
    )
    fit = fit_strategy(dataset, config)
    active = np.abs(fit.backtest.weight_y) + np.abs(fit.backtest.weight_x) > 0.0
    performance = build_performance_table(
        dates=fit.backtest.dates,
        gross_returns=fit.backtest.gross_returns,
        net_returns=fit.backtest.net_returns,
        turnover=fit.backtest.turnover,
        active=active,
        windows={
            "in_sample": (config.in_sample_start, config.in_sample_end),
            "out_of_sample": (config.out_of_sample_start, config.out_of_sample_end),
        },
        periods_per_year=config.periods_per_year,
        risk_free_rate_annual=config.risk_free_rate_annual,
    )

    tables = repo_root() / "02_output" / "tables"
    figures = repo_root() / "02_output" / "figures"
    exporter = _load_script("01_run_cointegration.py")
    plotter = _load_script("02_generate_plots.py")
    exporter.export_parameter_table(config, tables)
    exporter.export_cointegration_tables(report, tables)
    exporter.export_performance_table(performance, tables)
    _write_daily(dataset.prices, dataset.log_prices, fit, tables / "backtest_daily.csv")
    walk = run_walk_forward(dataset, config, fit.kalman)
    grid = _walk_forward_grid(walk, dataset.prices.index, config)
    exporter.export_walk_forward_grid(grid, tables)
    _write_walk_forward(walk, tables / "walk_forward_daily.csv")
    plotter.export_figures(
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
        output_dir=figures,
    )
    plotter.export_walk_forward_figures(
        dates=fit.backtest.dates,
        daily_net=fit.backtest.net_returns,
        walk_forward_net=walk.backtest.net_returns,
        grid=grid,
        in_sample_end=config.in_sample_end,
        out_of_sample_start=config.out_of_sample_start,
        output_dir=figures,
    )
    walk_active = np.abs(walk.backtest.weight_y) + np.abs(walk.backtest.weight_x) > 0.0
    walk_performance = build_performance_table(
        dates=walk.backtest.dates,
        gross_returns=walk.backtest.gross_returns,
        net_returns=walk.backtest.net_returns,
        turnover=walk.backtest.turnover,
        active=walk_active,
        windows={
            "in_sample": (config.in_sample_start, config.in_sample_end),
            "out_of_sample": (config.out_of_sample_start, config.out_of_sample_end),
        },
        periods_per_year=config.periods_per_year,
        risk_free_rate_annual=config.risk_free_rate_annual,
    )
    walk_performance.to_csv(tables / "walk_forward_performance.csv", index=False, encoding="utf-8")
    for _, row in performance.iterrows():
        LOGGER.info(
            "daily %s %s  ann=%.4f  sharpe=%.3f  maxDD=%.4f  turnover=%.4f",
            row["sample"],
            row["book"],
            row["annualized_return"],
            row["sharpe"],
            row["max_drawdown"],
            row["avg_daily_turnover"],
        )
    for _, row in walk_performance.iterrows():
        LOGGER.info(
            "walk-forward %s %s  ann=%.4f  sharpe=%.3f  maxDD=%.4f",
            row["sample"],
            row["book"],
            row["annualized_return"],
            row["sharpe"],
            row["max_drawdown"],
        )
    decision = min(walk.decision_index, len(dataset.prices) - 1)
    LOGGER.info(
        "In-sample best refresh: every %d bars. First walk-forward decision at %s.",
        walk.in_sample_best,
        dataset.prices.index[decision].date(),
    )
    LOGGER.info("Tables: %s", tables)
    LOGGER.info("Figures: %s", figures)


def _write_daily(
    prices: pd.DataFrame,
    log_prices: pd.DataFrame,
    fit: StrategyFit,
    path: Path,
) -> None:
    """Persist the causal state and the lagged book for audit."""
    y_name = prices.columns[0]
    x_name = prices.columns[1]
    frame = pd.DataFrame(
        {
            "date": pd.DatetimeIndex(fit.backtest.dates).strftime("%Y-%m-%d"),
            "price_y": prices[y_name].to_numpy(dtype=float),
            "price_x": prices[x_name].to_numpy(dtype=float),
            "log_y": log_prices[y_name].to_numpy(dtype=float),
            "log_x": log_prices[x_name].to_numpy(dtype=float),
            "alpha": fit.kalman.alpha,
            "beta": fit.kalman.beta,
            "forecast_error": fit.kalman.forecast_error,
            "innovation_variance": fit.kalman.innovation_variance,
            "zscore": fit.kalman.zscore,
            "signal": fit.signals,
            "weight_y": fit.backtest.weight_y,
            "weight_x": fit.backtest.weight_x,
            "gross_return": fit.backtest.gross_returns,
            "net_return": fit.backtest.net_returns,
            "turnover": fit.backtest.turnover,
            "trading_cost": fit.backtest.trading_cost,
            "borrow_cost": fit.backtest.borrow_cost,
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8")


def _walk_forward_grid(
    walk: WalkForwardResult,
    dates: pd.DatetimeIndex,
    config: ProjectConfig,
) -> pd.DataFrame:
    """One row per refresh horizon, scored on the net book of that fixed horizon."""
    index = pd.DatetimeIndex(dates)
    in_sample = (index >= pd.Timestamp(config.in_sample_start)) & (
        index <= pd.Timestamp(config.in_sample_end)
    )
    out_of_sample = (index >= pd.Timestamp(config.out_of_sample_start)) & (
        index <= pd.Timestamp(config.out_of_sample_end)
    )
    chosen = walk.chosen_horizon
    selected = chosen[walk.decision_index :] if walk.decision_index < chosen.shape[0] else chosen[:0]
    rows: list[dict[str, float | int | str]] = []
    for horizon, book in walk.books.items():
        net = book.backtest.net_returns
        active = np.abs(book.backtest.weight_y) + np.abs(book.backtest.weight_x) > 0.0
        in_stats = _window_stats(net, active, in_sample, config)
        out_stats = _window_stats(net, active, out_of_sample, config)
        rows.append(
            {
                "refit_every_days": horizon,
                "in_sample_ann_return": in_stats["annualized_return"],
                "in_sample_sharpe": in_stats["sharpe"],
                "in_sample_terminal_wealth": in_stats["terminal_wealth"],
                "in_sample_active": in_stats["n_active"],
                "out_of_sample_ann_return": out_stats["annualized_return"],
                "out_of_sample_sharpe": out_stats["sharpe"],
                "out_of_sample_terminal_wealth": out_stats["terminal_wealth"],
                "out_of_sample_active": out_stats["n_active"],
                "chosen_in_sample": "yes" if horizon == walk.in_sample_best else "no",
                "walk_forward_days": int(np.sum(selected == horizon)),
            }
        )
    return pd.DataFrame(rows)


def _window_stats(
    net: np.ndarray,
    active: np.ndarray,
    mask: np.ndarray,
    config: ProjectConfig,
) -> dict[str, float]:
    """Net Sharpe, growth, and terminal wealth on one calendar mask."""
    stats = compute_metrics(
        net[mask],
        np.zeros(int(np.sum(mask)), dtype=np.float64),
        active[mask],
        config.periods_per_year,
        config.risk_free_rate_annual,
    )
    wealth = np.cumprod(1.0 + net[mask])
    stats["terminal_wealth"] = float(wealth[-1])
    return stats


def _write_walk_forward(walk: WalkForwardResult, path: Path) -> None:
    """Persist the horizon chosen each day and the stitched book."""
    stitched_beta = np.zeros(walk.chosen_horizon.shape[0], dtype=np.float64)
    stitched_signal = np.zeros(walk.chosen_horizon.shape[0], dtype=np.float64)
    for horizon, book in walk.books.items():
        mask = walk.chosen_horizon == horizon
        stitched_beta[mask] = book.held_beta[mask]
        stitched_signal[mask] = book.signals[mask]
    frame = pd.DataFrame(
        {
            "date": pd.DatetimeIndex(walk.backtest.dates).strftime("%Y-%m-%d"),
            "chosen_horizon": walk.chosen_horizon,
            "beta": stitched_beta,
            "signal": stitched_signal,
            "weight_y": walk.backtest.weight_y,
            "weight_x": walk.backtest.weight_x,
            "gross_return": walk.backtest.gross_returns,
            "net_return": walk.backtest.net_returns,
            "turnover": walk.backtest.turnover,
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8")


def _load_script(filename: str) -> ModuleType:
    """Load a numbered script by path. The file name is not a valid identifier."""
    path = Path(__file__).resolve().parent / "scripts" / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    main()
