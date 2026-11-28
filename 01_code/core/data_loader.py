"""Download adjusted ETF closes and write the in-sample / out-of-sample splits.

Paths are anchored at the repository root so ``python 01_code/main.py`` works
from that root regardless of the caller's working directory.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


@dataclass(frozen=True)
class ProjectConfig:
    """Every tunable input of the study, read from ``config.yaml``."""

    y_ticker: str
    x_ticker: str
    in_sample_start: str
    in_sample_end: str
    out_of_sample_start: str
    out_of_sample_end: str
    delta: float
    obs_noise_var: float
    initial_state_covariance: float
    initial_alpha: float
    initial_beta: float
    entry_z: float
    exit_z: float
    stop_loss_z: float
    commission_bps: float
    slippage_bps: float
    short_borrow_annual_bps: float
    periods_per_year: int
    risk_free_rate_annual: float
    adf_regression: str
    adf_autolag: str
    johansen_det_order: int
    johansen_k_ar_diff: int
    significance: float
    refit_every_days: tuple[int, ...]
    min_history: int
    train_window: int
    z_lookback: int
    selection_block: int
    selection_lookback: int
    min_active_days: int


@dataclass(frozen=True)
class PriceDataset:
    """Aligned adjusted closes and log prices for the full study window.

    Attributes
    ----------
    prices, log_prices : pd.DataFrame
        Union of the in-sample and out-of-sample bars. Columns are
        ``(y_ticker, x_ticker)``.
    in_sample_prices, out_of_sample_prices : pd.DataFrame
        Level splits.
    in_sample_log_prices, out_of_sample_log_prices : pd.DataFrame
        Log-price splits. Cointegration uses only the in-sample frame.
    """

    prices: pd.DataFrame
    log_prices: pd.DataFrame
    in_sample_prices: pd.DataFrame
    out_of_sample_prices: pd.DataFrame
    in_sample_log_prices: pd.DataFrame
    out_of_sample_log_prices: pd.DataFrame


def repo_root() -> Path:
    """Return the repository root.

    This file lives at ``01_code/core/data_loader.py``, so the root is two
    parents above ``01_code``.
    """
    return Path(__file__).resolve().parents[2]


def default_config_path() -> Path:
    """Return the path of ``01_code/config.yaml``."""
    return repo_root() / "01_code" / "config.yaml"


def load_config(path: Path | None = None) -> ProjectConfig:
    """Load and validate the study configuration.

    Parameters
    ----------
    path : Path or None
        YAML file. Defaults to ``01_code/config.yaml``.

    Returns
    -------
    ProjectConfig
        Validated configuration. Date bounds are inclusive calendar dates.
    """
    config_path = default_config_path() if path is None else Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"Config at {config_path} is not a mapping.")

    pair = _section(raw, "pair")
    sample = _section(raw, "sample")
    in_sample = _section(sample, "in_sample")
    out_of_sample = _section(sample, "out_of_sample")
    kalman = _section(raw, "kalman")
    signals = _section(raw, "signals")
    costs = _section(raw, "costs")
    evaluation = _section(raw, "evaluation")
    coint = _section(raw, "cointegration")
    walk = _section(raw, "walk_forward")

    config = ProjectConfig(
        y_ticker=_as_ticker(pair, "y"),
        x_ticker=_as_ticker(pair, "x"),
        in_sample_start=_as_date(in_sample, "start"),
        in_sample_end=_as_date(in_sample, "end"),
        out_of_sample_start=_as_date(out_of_sample, "start"),
        out_of_sample_end=_as_date(out_of_sample, "end"),
        delta=_as_float(kalman, "delta"),
        obs_noise_var=_as_float(kalman, "obs_noise_var"),
        initial_state_covariance=_as_float(kalman, "initial_state_covariance"),
        initial_alpha=_as_float(kalman, "initial_alpha"),
        initial_beta=_as_float(kalman, "initial_beta"),
        entry_z=_as_float(signals, "entry_z"),
        exit_z=_as_float(signals, "exit_z"),
        stop_loss_z=_as_float(signals, "stop_loss_z"),
        commission_bps=_as_float(costs, "commission_bps"),
        slippage_bps=_as_float(costs, "slippage_bps"),
        short_borrow_annual_bps=_as_float(costs, "short_borrow_annual_bps"),
        periods_per_year=_as_int(evaluation, "periods_per_year"),
        risk_free_rate_annual=_as_float(evaluation, "risk_free_rate_annual"),
        adf_regression=str(coint["adf_regression"]),
        adf_autolag=str(coint["adf_autolag"]),
        johansen_det_order=_as_int(coint, "johansen_det_order"),
        johansen_k_ar_diff=_as_int(coint, "johansen_k_ar_diff"),
        significance=_as_float(coint, "significance"),
        refit_every_days=_as_int_tuple(walk, "refit_every_days"),
        min_history=_as_int(walk, "min_history"),
        train_window=_as_int(walk, "train_window"),
        z_lookback=_as_int(walk, "z_lookback"),
        selection_block=_as_int(walk, "selection_block"),
        selection_lookback=_as_int(walk, "selection_lookback"),
        min_active_days=_as_int(walk, "min_active_days"),
    )
    _validate(config)
    return config


def prepare_price_dataset(config: ProjectConfig) -> PriceDataset:
    """Fetch adjusted closes, persist them, and return aligned splits.

    Raw adjusted closes go to ``00_data/raw/adjusted_close.csv``. Level and
    log-price splits go to ``00_data/processed/``. The download end is the
    calendar day after ``out_of_sample_end`` because Yahoo treats ``end`` as
    exclusive. With ``auto_adjust=True``, the Close column is split- and
    dividend-adjusted.

    Parameters
    ----------
    config : ProjectConfig
        Tickers and inclusive sample bounds.

    Returns
    -------
    PriceDataset
        Inner-joined prices covering the in-sample and out-of-sample windows.
    """
    start = config.in_sample_start
    end_inclusive = pd.Timestamp(config.out_of_sample_end)
    end_exclusive = (end_inclusive + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    downloaded = _download_adjusted_close(
        (config.y_ticker, config.x_ticker),
        start,
        end_exclusive,
    )
    prices = _extract_close(downloaded, config.y_ticker, config.x_ticker)
    if prices.empty:
        raise RuntimeError("Adjusted-close panel is empty after alignment.")
    if (prices.to_numpy() <= 0.0).any():
        raise RuntimeError("Adjusted closes must be strictly positive.")

    full = prices.loc[
        _between(prices.index, config.in_sample_start, config.out_of_sample_end)
    ].copy()
    in_sample = full.loc[
        _between(full.index, config.in_sample_start, config.in_sample_end)
    ].copy()
    out_of_sample = full.loc[
        _between(full.index, config.out_of_sample_start, config.out_of_sample_end)
    ].copy()
    # Drop any bar that sits in a configured gap between the two windows.
    full = pd.concat([in_sample, out_of_sample]).sort_index()
    if full.index.has_duplicates or not full.index.is_monotonic_increasing:
        raise RuntimeError("Aligned price index is not strictly increasing.")
    if in_sample.empty or out_of_sample.empty:
        raise RuntimeError(
            "One of the configured samples has no bars. "
            f"Downloaded {prices.index.min().date()} to {prices.index.max().date()}."
        )

    log_values = np.log(full.to_numpy(dtype=np.float64))
    log_prices = pd.DataFrame(log_values, index=full.index, columns=full.columns)
    log_prices.index.name = "date"
    in_log = log_prices.loc[in_sample.index].copy()
    out_log = log_prices.loc[out_of_sample.index].copy()
    dataset = PriceDataset(
        prices=full,
        log_prices=log_prices,
        in_sample_prices=in_sample,
        out_of_sample_prices=out_of_sample,
        in_sample_log_prices=in_log,
        out_of_sample_log_prices=out_log,
    )
    _persist(dataset)
    return dataset


def _download_adjusted_close(
    tickers: tuple[str, str],
    start: str,
    end_exclusive: str,
) -> pd.DataFrame:
    """Download the adjusted OHLC panel. ``end_exclusive`` is not included."""
    import yfinance as yf

    frame = yf.download(
        tickers=list(tickers),
        start=start,
        end=end_exclusive,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if frame is None or frame.empty:
        raise RuntimeError(
            f"yfinance returned no rows for {tickers} from {start} to {end_exclusive}."
        )
    return frame


def _extract_close(downloaded: pd.DataFrame, y_ticker: str, x_ticker: str) -> pd.DataFrame:
    """Pull the adjusted Close columns and inner-join the two tickers."""
    frame = downloaded
    if isinstance(frame.columns, pd.MultiIndex):
        levels = {str(name) for name in frame.columns.get_level_values(0)}
        if "Close" in levels:
            frame = frame["Close"]
        elif "Adj Close" in levels:
            frame = frame["Adj Close"]
        else:
            raise RuntimeError(f"No Close column in {list(frame.columns)}")
    missing = [ticker for ticker in (y_ticker, x_ticker) if ticker not in frame.columns]
    if missing:
        raise RuntimeError(
            f"Missing adjusted close for {missing}. Columns: {list(frame.columns)}"
        )
    close = frame.loc[:, [y_ticker, x_ticker]].apply(pd.to_numeric, errors="coerce")
    index = pd.to_datetime(close.index)
    if getattr(index, "tz", None) is not None:
        index = index.tz_convert(None)
    close.index = pd.DatetimeIndex(index).normalize()
    close.index.name = "date"
    close = close[~close.index.duplicated(keep="last")].sort_index()
    return close.dropna(how="any")


def _persist(dataset: PriceDataset) -> None:
    """Write the raw panel and the processed in-sample / out-of-sample splits."""
    root = repo_root()
    raw_dir = root / "00_data" / "raw"
    processed = root / "00_data" / "processed"
    _save_frame(dataset.prices, raw_dir / "adjusted_close.csv")
    _save_frame(dataset.in_sample_prices, processed / "in_sample_prices.csv")
    _save_frame(dataset.out_of_sample_prices, processed / "out_of_sample_prices.csv")
    _save_frame(dataset.in_sample_log_prices, processed / "in_sample_log_prices.csv")
    _save_frame(
        dataset.out_of_sample_log_prices,
        processed / "out_of_sample_log_prices.csv",
    )


def _save_frame(frame: pd.DataFrame, path: Path) -> None:
    """Write a date-indexed frame as UTF-8 CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=True, encoding="utf-8")


def _between(index: pd.DatetimeIndex, start: str, end: str) -> np.ndarray:
    """Inclusive calendar mask."""
    return (index >= pd.Timestamp(start)) & (index <= pd.Timestamp(end))


def _section(raw: dict, name: str) -> dict:
    """Return a nested mapping or raise."""
    block = raw.get(name)
    if not isinstance(block, dict):
        raise ValueError(f"Config section '{name}' is missing or not a mapping.")
    return block


def _as_ticker(block: dict, key: str) -> str:
    """Return a non-empty ticker symbol."""
    value = str(block.get(key, "")).strip()
    if not value:
        raise ValueError(f"Ticker '{key}' is empty.")
    return value


def _as_date(block: dict, key: str) -> str:
    """Return an ISO date after checking that it parses."""
    value = str(block[key])
    pd.Timestamp(value)
    return value


def _as_float(block: dict, key: str) -> float:
    """Return a finite float."""
    value = float(block[key])
    if not np.isfinite(value):
        raise ValueError(f"Config value '{key}' is not finite.")
    return value


def _as_int_tuple(block: dict, key: str) -> tuple[int, ...]:
    """Return a non-empty tuple of positive integers."""
    raw = block.get(key)
    if isinstance(raw, int | float) and not isinstance(raw, bool):
        raw = [raw]
    if not isinstance(raw, list | tuple) or len(raw) == 0:
        raise ValueError(f"Config value '{key}' must be a non-empty list of integers.")
    values: list[int] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int | float):
            raise ValueError(f"Config value '{key}' must contain integers.")
        if int(item) != float(item):
            raise ValueError(f"Config value '{key}' must contain integers.")
        values.append(int(item))
    return tuple(values)


def _as_int(block: dict, key: str) -> int:
    """Return an integer, rejecting booleans that would silently cast."""
    value = block[key]
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"Config value '{key}' must be an integer.")
    if int(value) != float(value):
        raise ValueError(f"Config value '{key}' must be an integer.")
    return int(value)


def _validate(config: ProjectConfig) -> None:
    """Reject configurations that would leak sample bounds or break the model."""
    if config.y_ticker == config.x_ticker:
        raise ValueError("The two pair tickers must be different.")
    in_start = pd.Timestamp(config.in_sample_start)
    in_end = pd.Timestamp(config.in_sample_end)
    out_start = pd.Timestamp(config.out_of_sample_start)
    out_end = pd.Timestamp(config.out_of_sample_end)
    if not (in_start <= in_end < out_start <= out_end):
        raise ValueError(
            "Require in_sample_start <= in_sample_end < "
            "out_of_sample_start <= out_of_sample_end."
        )
    if not (0.0 <= config.delta < 1.0):
        raise ValueError("kalman.delta must lie in [0, 1).")
    if config.obs_noise_var <= 0.0 or config.initial_state_covariance <= 0.0:
        raise ValueError("Kalman variances must be positive.")
    if not (0.0 <= config.exit_z < config.entry_z < config.stop_loss_z):
        raise ValueError("Require 0 <= exit_z < entry_z < stop_loss_z.")
    for name, value in (
        ("commission_bps", config.commission_bps),
        ("slippage_bps", config.slippage_bps),
        ("short_borrow_annual_bps", config.short_borrow_annual_bps),
    ):
        if value < 0.0:
            raise ValueError(f"{name} must be non-negative.")
    if config.periods_per_year < 1:
        raise ValueError("periods_per_year must be positive.")
    if config.johansen_det_order not in (-1, 0, 1):
        raise ValueError("johansen_det_order must be -1, 0, or 1.")
    if config.johansen_k_ar_diff < 0:
        raise ValueError("johansen_k_ar_diff must be non-negative.")
    if config.significance not in (0.01, 0.05, 0.10):
        raise ValueError("significance must be 0.01, 0.05, or 0.10.")
    horizons = config.refit_every_days
    if len(set(horizons)) != len(horizons) or any(item < 1 for item in horizons):
        raise ValueError("refit_every_days must be unique positive integers.")
    if config.z_lookback < 2:
        raise ValueError("z_lookback must be at least 2.")
    if config.train_window < config.z_lookback:
        raise ValueError("train_window must be at least z_lookback.")
    if config.min_history < config.train_window:
        raise ValueError(
            "min_history must be at least train_window, so the first hedge "
            "is fit on a full window of that length."
        )
    if config.selection_block < 1 or config.selection_lookback < 2:
        raise ValueError("selection_block and selection_lookback are too small.")
    if config.min_active_days < 1:
        raise ValueError("min_active_days must be positive.")
