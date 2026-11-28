"""Screen every pair among the configured energy names.

Run from the repository root::

    python 01_code/scripts/03_screen_energy_pairs.py

For each unordered pair both orientations are estimated. The orientation is
chosen by in-sample net Sharpe of the 252-day rolling hedge. Out-of-sample
results are reported and are not used to pick the direction. A pair is
marked as passing both windows when that chosen book finishes with net
wealth above 1 in each window and spends at least 20 days in the market in
each. Observation variance and the state-noise scale are fit on the
in-sample window only, with the same rule as the single-pair study:
innovation variance of the static residual, then the delta that puts the
in-sample z-score near unit scale.
"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from core.backtester import run_backtest  # noqa: E402
from core.data_loader import load_config, repo_root  # noqa: E402
from core.kalman_filter import kalman_filter  # noqa: E402
from core.metrics import compute_metrics  # noqa: E402
from core.signal_generator import generate_signals  # noqa: E402
from core.walk_forward import residual_zscore, rolling_kalman_endpoint  # noqa: E402

DELTAS = (1.0e-4, 3.0e-5, 1.0e-5, 3.0e-6, 1.0e-6, 3.0e-7, 1.0e-7, 3.0e-8, 1.0e-8)
MIN_ACTIVE = 20


def main() -> None:
    """Download the universe and write the pair screen."""
    config = load_config()
    tickers = _screen_tickers()
    prices = _download_panel(
        tickers,
        config.in_sample_start,
        config.out_of_sample_end,
    )
    in_bounds = (
        pd.Timestamp(config.in_sample_start),
        pd.Timestamp(config.in_sample_end),
    )
    out_bounds = (
        pd.Timestamp(config.out_of_sample_start),
        pd.Timestamp(config.out_of_sample_end),
    )
    rows: list[dict[str, object]] = []
    pairs = list(combinations(tickers, 2))
    for i, (left, right) in enumerate(pairs, start=1):
        print(f"{i}/{len(pairs)}  {left}/{right}", flush=True)
        rows.append(
            _best_orientation(prices, left, right, config, in_bounds, out_bounds)
        )
    frame = pd.DataFrame(rows).sort_values(
        ["passes_both", "in_sample_sharpe"],
        ascending=[False, False],
    )
    output = repo_root() / "02_output" / "tables"
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "energy_pair_screen.csv", index=False, encoding="utf-8")
    _write_tex(frame, output / "energy_pair_screen.tex")
    _write_leader_figure(frame, prices, config, in_bounds)
    passed = frame[frame["passes_both"] == "yes"]
    print(f"pairs {len(frame)}  pass both windows {len(passed)}", flush=True)
    if not passed.empty:
        print(passed[["y", "x", "in_sample_sharpe", "out_of_sample_sharpe"]].head(15).to_string(index=False))


def _best_orientation(
    prices: pd.DataFrame,
    left: str,
    right: str,
    config: object,
    in_bounds: tuple[pd.Timestamp, pd.Timestamp],
    out_bounds: tuple[pd.Timestamp, pd.Timestamp],
) -> dict[str, object]:
    """Keep the direction with the higher in-sample rolling-hedge Sharpe."""
    first = _evaluate(prices, left, right, config, in_bounds, out_bounds)
    second = _evaluate(prices, right, left, config, in_bounds, out_bounds)
    if _score(first) >= _score(second):
        return first
    return second


def _score(row: dict[str, object]) -> float:
    """In-sample net Sharpe, or a sentinel when the pair cannot be scored."""
    value = row["in_sample_sharpe"]
    if isinstance(value, float) and np.isfinite(value):
        return value
    return -np.inf


def _evaluate(
    prices: pd.DataFrame,
    y_name: str,
    x_name: str,
    config: object,
    in_bounds: tuple[pd.Timestamp, pd.Timestamp],
    out_bounds: tuple[pd.Timestamp, pd.Timestamp],
) -> dict[str, object]:
    """Score one ordered pair. The orientation is not chosen here."""
    pair = prices[[y_name, x_name]].dropna()
    in_mask = np.asarray(
        (pair.index >= in_bounds[0]) & (pair.index <= in_bounds[1]),
        dtype=bool,
    )
    out_mask = np.asarray(
        (pair.index >= out_bounds[0]) & (pair.index <= out_bounds[1]),
        dtype=bool,
    )
    empty = _empty_row(y_name, x_name, int(in_mask.sum()), int(out_mask.sum()))
    if int(in_mask.sum()) < config.train_window or int(out_mask.sum()) < 60:
        return empty
    log_prices = np.log(pair.to_numpy(dtype=np.float64))
    log_y = log_prices[:, 0]
    log_x = log_prices[:, 1]
    levels = pair.to_numpy(dtype=np.float64)
    in_y = log_y[in_mask]
    in_x = log_x[in_mask]
    ve = _innovation_variance(in_y, in_x)
    if not np.isfinite(ve) or ve <= 0.0:
        return empty
    delta = _delta_for_unit_z(in_y, in_x, ve)
    kalman = kalman_filter(
        log_y,
        log_x,
        delta=delta,
        obs_noise_var=ve,
        initial_state_covariance=config.initial_state_covariance,
        initial_alpha=config.initial_alpha,
        initial_beta=config.initial_beta,
    )
    daily = _book(
        levels[:, 0],
        levels[:, 1],
        pair.index,
        kalman.beta,
        kalman.zscore,
        config,
        burn=0,
    )
    alpha, beta = rolling_kalman_endpoint(
        log_y,
        log_x,
        train_window=config.train_window,
        delta=delta,
        obs_noise_var=ve,
        initial_state_covariance=config.initial_state_covariance,
        initial_alpha=config.initial_alpha,
        initial_beta=config.initial_beta,
    )
    zscore = residual_zscore(
        log_y,
        log_x,
        alpha,
        beta,
        config.min_history,
        config.z_lookback,
    )
    rolling = _book(
        levels[:, 0],
        levels[:, 1],
        pair.index,
        beta,
        zscore,
        config,
        burn=config.min_history - 1,
    )
    in_roll = _slice_metrics(rolling, in_mask, config)
    out_roll = _slice_metrics(rolling, out_mask, config)
    in_daily = _slice_metrics(daily, in_mask, config)
    out_daily = _slice_metrics(daily, out_mask, config)
    passes = (
        in_roll["terminal_wealth"] > 1.0
        and out_roll["terminal_wealth"] > 1.0
        and in_roll["n_active"] >= MIN_ACTIVE
        and out_roll["n_active"] >= MIN_ACTIVE
    )
    return {
        "y": y_name,
        "x": x_name,
        "n_in_sample": int(in_mask.sum()),
        "n_out_of_sample": int(out_mask.sum()),
        "delta": delta,
        "obs_noise_var": ve,
        "in_sample_sharpe": in_roll["sharpe"],
        "in_sample_ann_return": in_roll["annualized_return"],
        "in_sample_wealth": in_roll["terminal_wealth"],
        "in_sample_active": in_roll["n_active"],
        "out_of_sample_sharpe": out_roll["sharpe"],
        "out_of_sample_ann_return": out_roll["annualized_return"],
        "out_of_sample_wealth": out_roll["terminal_wealth"],
        "out_of_sample_active": out_roll["n_active"],
        "daily_in_sample_sharpe": in_daily["sharpe"],
        "daily_out_of_sample_sharpe": out_daily["sharpe"],
        "daily_out_of_sample_wealth": out_daily["terminal_wealth"],
        "passes_both": "yes" if passes else "no",
    }


def _book(
    prices_y: np.ndarray,
    prices_x: np.ndarray,
    dates: pd.DatetimeIndex,
    beta: np.ndarray,
    zscore: np.ndarray,
    config: object,
    burn: int,
) -> object:
    """Lagged backtest. Signals before ``burn`` stay flat."""
    signals = generate_signals(
        zscore,
        entry_z=config.entry_z,
        exit_z=config.exit_z,
        stop_loss_z=config.stop_loss_z,
    )
    if burn > 0:
        signals[:burn] = 0.0
    return run_backtest(
        prices_y=prices_y,
        prices_x=prices_x,
        beta=beta,
        signals=signals,
        commission_bps=config.commission_bps,
        slippage_bps=config.slippage_bps,
        short_borrow_annual_bps=config.short_borrow_annual_bps,
        periods_per_year=config.periods_per_year,
        dates=dates,
    )


def _slice_metrics(backtest: object, mask: np.ndarray, config: object) -> dict[str, float]:
    """Net performance on one calendar mask, plus terminal wealth."""
    net = backtest.net_returns[mask]
    active = (np.abs(backtest.weight_y) + np.abs(backtest.weight_x) > 0.0)[mask]
    stats = compute_metrics(
        net,
        np.zeros(net.shape[0], dtype=np.float64),
        active,
        config.periods_per_year,
        config.risk_free_rate_annual,
    )
    stats["terminal_wealth"] = float(np.prod(1.0 + net))
    return stats


def _innovation_variance(log_y: np.ndarray, log_x: np.ndarray) -> float:
    """Variance of the in-sample static-residual innovation."""
    design = np.column_stack([np.ones(log_y.shape[0]), log_x])
    coef, *_ = np.linalg.lstsq(design, log_y, rcond=None)
    residual = log_y - design @ coef
    lagged = residual[:-1]
    change = np.diff(residual)
    reg = np.column_stack([np.ones(lagged.shape[0]), lagged])
    slope, *_ = np.linalg.lstsq(reg, change, rcond=None)
    innovation = change - reg @ slope
    return float(np.var(innovation, ddof=1))


def _delta_for_unit_z(log_y: np.ndarray, log_x: np.ndarray, ve: float) -> float:
    """In-sample delta that brings the z-score standard deviation nearest to 1."""
    best_delta = DELTAS[0]
    best_gap = np.inf
    for delta in DELTAS:
        result = kalman_filter(
            log_y,
            log_x,
            delta=delta,
            obs_noise_var=ve,
            initial_state_covariance=1.0,
            initial_alpha=0.0,
            initial_beta=0.0,
        )
        scale = float(np.std(result.zscore[20:], ddof=1))
        gap = abs(scale - 1.0)
        if gap < best_gap:
            best_gap = gap
            best_delta = delta
    return best_delta


def _empty_row(y_name: str, x_name: str, n_in: int, n_out: int) -> dict[str, object]:
    """A pair that does not have enough overlapping bars."""
    nan = float("nan")
    return {
        "y": y_name,
        "x": x_name,
        "n_in_sample": n_in,
        "n_out_of_sample": n_out,
        "delta": nan,
        "obs_noise_var": nan,
        "in_sample_sharpe": nan,
        "in_sample_ann_return": nan,
        "in_sample_wealth": nan,
        "in_sample_active": 0,
        "out_of_sample_sharpe": nan,
        "out_of_sample_ann_return": nan,
        "out_of_sample_wealth": nan,
        "out_of_sample_active": 0,
        "daily_in_sample_sharpe": nan,
        "daily_out_of_sample_sharpe": nan,
        "daily_out_of_sample_wealth": nan,
        "passes_both": "no",
    }


def _download_panel(tickers: list[str], start: str, end_inclusive: str) -> pd.DataFrame:
    """Adjusted closes for the whole universe, inner-joined on the calendar."""
    import yfinance as yf

    end_exclusive = (pd.Timestamp(end_inclusive) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    downloaded = yf.download(
        tickers=tickers,
        start=start,
        end=end_exclusive,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if downloaded is None or downloaded.empty:
        raise RuntimeError("yfinance returned no rows for the energy universe.")
    frame = downloaded
    if isinstance(frame.columns, pd.MultiIndex):
        levels = {str(name) for name in frame.columns.get_level_values(0)}
        if "Close" in levels:
            frame = frame["Close"]
        elif "Adj Close" in levels:
            frame = frame["Adj Close"]
        else:
            raise RuntimeError(f"No Close column in {list(frame.columns)}")
    missing = [ticker for ticker in tickers if ticker not in frame.columns]
    if missing:
        raise RuntimeError(f"Missing adjusted close for {missing}.")
    close = frame.loc[:, tickers].apply(pd.to_numeric, errors="coerce")
    index = pd.to_datetime(close.index)
    if getattr(index, "tz", None) is not None:
        index = index.tz_convert(None)
    close.index = pd.DatetimeIndex(index).normalize()
    close = close[~close.index.duplicated(keep="last")].sort_index()
    return close


def _screen_tickers() -> list[str]:
    """Read the energy universe from ``config.yaml``."""
    path = repo_root() / "01_code" / "config.yaml"
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    screen = raw.get("screen", {})
    tickers = screen.get("tickers")
    if not isinstance(tickers, list) or len(tickers) < 2:
        raise ValueError("screen.tickers must list at least two symbols.")
    cleaned = [str(ticker).strip() for ticker in tickers]
    if len(set(cleaned)) != len(cleaned):
        raise ValueError("screen.tickers contains a duplicate.")
    return cleaned


def _write_leader_figure(
    frame: pd.DataFrame,
    prices: pd.DataFrame,
    config: object,
    in_bounds: tuple[pd.Timestamp, pd.Timestamp],
) -> None:
    """Two-panel wealth chart for the in-sample leader that also gains out of sample."""
    passed = frame[frame["passes_both"] == "yes"]
    if passed.empty:
        return
    leader = passed.iloc[0]
    y_name = str(leader["y"])
    x_name = str(leader["x"])
    backtest = _rolling_backtest(prices, y_name, x_name, config, in_bounds)
    if backtest is None:
        return
    _save_pnl(
        backtest.dates,
        backtest.gross_returns,
        backtest.net_returns,
        config.in_sample_end,
        config.out_of_sample_start,
        f"{y_name} / {x_name}",
        repo_root() / "02_output" / "figures" / "energy_best_pnl",
    )


def _rolling_backtest(
    prices: pd.DataFrame,
    y_name: str,
    x_name: str,
    config: object,
    in_bounds: tuple[pd.Timestamp, pd.Timestamp],
):
    """Lagged 252-day hedge for one ordered pair. ``None`` when the sample is short."""
    pair = prices[[y_name, x_name]].dropna()
    in_mask = np.asarray(
        (pair.index >= in_bounds[0]) & (pair.index <= in_bounds[1]),
        dtype=bool,
    )
    if int(in_mask.sum()) < config.train_window:
        return None
    log_prices = np.log(pair.to_numpy(dtype=np.float64))
    log_y = log_prices[:, 0]
    log_x = log_prices[:, 1]
    ve = _innovation_variance(log_y[in_mask], log_x[in_mask])
    if not np.isfinite(ve) or ve <= 0.0:
        return None
    delta = _delta_for_unit_z(log_y[in_mask], log_x[in_mask], ve)
    alpha, beta = rolling_kalman_endpoint(
        log_y,
        log_x,
        train_window=config.train_window,
        delta=delta,
        obs_noise_var=ve,
        initial_state_covariance=config.initial_state_covariance,
        initial_alpha=config.initial_alpha,
        initial_beta=config.initial_beta,
    )
    zscore = residual_zscore(
        log_y,
        log_x,
        alpha,
        beta,
        config.min_history,
        config.z_lookback,
    )
    levels = pair.to_numpy(dtype=np.float64)
    return _book(
        levels[:, 0],
        levels[:, 1],
        pair.index,
        beta,
        zscore,
        config,
        burn=config.min_history - 1,
    )


def _save_pnl(
    dates: pd.DatetimeIndex,
    gross_returns: np.ndarray,
    net_returns: np.ndarray,
    in_sample_end: str,
    out_of_sample_start: str,
    pair: str,
    stem: Path,
) -> None:
    """Write the in-sample and out-of-sample wealth panels."""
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
    windows = (
        ("In sample", dates <= pd.Timestamp(in_sample_end)),
        ("Out of sample", dates >= pd.Timestamp(out_of_sample_start)),
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6), sharey=True)
    for ax, (title, mask) in zip(axes, windows):
        gross_wealth = np.cumprod(1.0 + gross_returns[mask])
        net_wealth = np.cumprod(1.0 + net_returns[mask])
        ax.plot(dates[mask], gross_wealth, color="#7A7A7A", lw=1.2, label="Gross")
        ax.plot(dates[mask], net_wealth, color="#12355B", lw=1.3, label="Net of costs")
        ax.axhline(1.0, color="#9AA0A6", lw=0.6)
        ax.set_title(title)
        ax.set_xlabel("Date")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.legend(frameon=False, ncol=2, loc="best")
    axes[0].set_ylabel("Wealth")
    fig.suptitle(f"{pair} growth of $1")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.12)
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def _write_tex(frame: pd.DataFrame, path: Path) -> None:
    """Booktabs fragment for pairs with net wealth above 1 in both windows."""
    shown = frame[frame["passes_both"] == "yes"].copy()
    lines = [
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"y & x & IS Sharpe & IS wealth & OOS Sharpe & OOS wealth & IS active & OOS active \\",
        r"\midrule",
    ]
    if shown.empty:
        lines.append(r"\multicolumn{8}{l}{No pair finishes above 1 in both windows.} \\")
    else:
        for _, row in shown.iterrows():
            lines.append(
                f"{row['y']} & {row['x']} & {row['in_sample_sharpe']:.3f} & "
                f"{row['in_sample_wealth']:.3f} & {row['out_of_sample_sharpe']:.3f} & "
                f"{row['out_of_sample_wealth']:.3f} & {int(row['in_sample_active'])} & "
                f"{int(row['out_of_sample_active'])} \\\\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def _plot_saved_leader() -> None:
    """Redraw the saved in-sample leader without rescoring the other pairs."""
    config = load_config()
    frame = pd.read_csv(repo_root() / "02_output" / "tables" / "energy_pair_screen.csv")
    passed = frame[frame["passes_both"] == "yes"]
    if passed.empty:
        raise RuntimeError("No screened pair finishes above 1 in both windows.")
    leader = passed.iloc[0]
    prices = _download_panel(
        [str(leader["y"]), str(leader["x"])],
        config.in_sample_start,
        config.out_of_sample_end,
    )
    bounds = (pd.Timestamp(config.in_sample_start), pd.Timestamp(config.in_sample_end))
    _write_leader_figure(frame, prices, config, bounds)
    backtest = _rolling_backtest(
        prices,
        str(leader["y"]),
        str(leader["x"]),
        config,
        bounds,
    )
    dates = backtest.dates
    net = backtest.net_returns
    in_mask = dates <= pd.Timestamp(config.in_sample_end)
    out_mask = dates >= pd.Timestamp(config.out_of_sample_start)
    print(
        leader["y"],
        leader["x"],
        "IS",
        float(np.prod(1.0 + net[in_mask])),
        "OOS",
        float(np.prod(1.0 + net[out_mask])),
    )


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--figure":
        _plot_saved_leader()
    else:
        main()
