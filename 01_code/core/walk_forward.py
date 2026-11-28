"""Walk-forward choice of how often the filtered hedge is refreshed.

Each candidate re-estimates alpha and beta on a trailing window of fixed
length and then holds that hedge for ``h`` bars. The window ends at the
refresh date. Once ``train_window`` bars exist, older prices drop out and
the training length does not grow. The walk-forward does not search on the
test block. At the close before a block it scores each horizon on a trailing
window and then follows that horizon until the next decision.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from core.backtester import BacktestResult, run_backtest
from core.data_loader import PriceDataset, ProjectConfig
from core.metrics import compute_metrics
from core.signal_generator import generate_signals


@dataclass(frozen=True)
class FrozenBook:
    """One causal policy that refreshes the hedge every ``horizon`` bars."""

    horizon: int
    held_alpha: np.ndarray
    held_beta: np.ndarray
    zscore: np.ndarray
    signals: np.ndarray
    backtest: BacktestResult


@dataclass(frozen=True)
class WalkForwardResult:
    """Grid of refresh horizons and the path that re-selects among them.

    Attributes
    ----------
    books : dict[int, FrozenBook]
        One fully causal book per refresh horizon.
    chosen_horizon : np.ndarray
        Horizon followed on each bar. Before the first decision this is the
        default (the shortest horizon). Shape ``(n,)``.
    backtest : BacktestResult
        Lagged book of the stitched beta and signal. Turnover on a switch
        is the change between the two policies, not the internal turnover
        of either one.
    in_sample_best : int
        Horizon with the highest in-sample net Sharpe. Ties go to the
        shorter horizon. This is not the walk-forward path.
    decision_index : int
        First bar whose horizon was chosen from a trailing score.
    """

    books: dict[int, FrozenBook]
    chosen_horizon: np.ndarray
    backtest: BacktestResult
    in_sample_best: int
    decision_index: int


def hold_filtered_state(
    values: np.ndarray,
    refresh_every: int,
    min_history: int,
) -> np.ndarray:
    """Sample a filtered path and hold each sample for ``refresh_every`` bars.

    The value on bar ``t`` equals ``values[r]``, where ``r`` is the latest
    refresh index at or before ``t``. Refreshes start at ``min_history - 1``.
    Bars before that are zero. ``values[r]`` is known at the close of ``r``
    and does not depend on later observations.

    Parameters
    ----------
    values : np.ndarray
        Causal filtered series. Shape ``(n,)``.
    refresh_every : int
        Positive holding period, in bars.
    min_history : int
        Number of bars required before the first sample. The first refresh
        index is ``min_history - 1``.

    Returns
    -------
    np.ndarray
        Piecewise-constant series. Shape ``(n,)``.
    """
    series = np.asarray(values, dtype=np.float64)
    if series.ndim != 1:
        raise ValueError("values must be one-dimensional.")
    if refresh_every < 1:
        raise ValueError("refresh_every must be a positive integer.")
    if min_history < 1:
        raise ValueError("min_history must be a positive integer.")
    held = np.zeros(series.shape[0], dtype=np.float64)
    cursor = min_history - 1
    if cursor < 0 or cursor >= series.shape[0]:
        return held
    while cursor < series.shape[0]:
        nxt = min(series.shape[0], cursor + refresh_every)
        held[cursor:nxt] = series[cursor]
        cursor = nxt
    return held


def rolling_kalman_endpoint(
    log_y: np.ndarray,
    log_x: np.ndarray,
    train_window: int,
    delta: float,
    obs_noise_var: float,
    initial_state_covariance: float,
    initial_alpha: float,
    initial_beta: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit the hedge at each date on the last ``train_window`` bars only.

    The state stored at ``t`` is the filtered endpoint of a Kalman run on
    ``[t - train_window + 1, t]``. Dates before a full window are zero.
    A price older than the window does not enter the fit, and no price
    after ``t`` does either.

    Parameters
    ----------
    log_y, log_x : np.ndarray
        Aligned log prices. Shape ``(n,)``.
    train_window : int
        Fixed training length, in bars.
    delta, obs_noise_var, initial_state_covariance : float
        Kalman inputs. The same prior is used at the start of every window.
    initial_alpha, initial_beta : float
        Prior mean at the start of every window.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Endpoint intercept and slope. Shape ``(n,)`` each.
    """
    y = np.asarray(log_y, dtype=np.float64)
    x = np.asarray(log_x, dtype=np.float64)
    if y.ndim != 1 or x.shape != y.shape:
        raise ValueError("log_y and log_x must be one-dimensional and aligned.")
    if train_window < 2:
        raise ValueError("train_window must be at least 2.")
    n_obs = y.shape[0]
    alpha = np.zeros(n_obs, dtype=np.float64)
    beta = np.zeros(n_obs, dtype=np.float64)
    first = train_window - 1
    if first >= n_obs:
        return alpha, beta
    for t in range(first, n_obs):
        start = t - train_window + 1
        alpha[t], beta[t] = _kalman_endpoint(
            y[start : t + 1],
            x[start : t + 1],
            delta,
            obs_noise_var,
            initial_state_covariance,
            initial_alpha,
            initial_beta,
        )
    return alpha, beta


def _kalman_endpoint(
    y: np.ndarray,
    x: np.ndarray,
    delta: float,
    obs_noise_var: float,
    initial_state_covariance: float,
    initial_alpha: float,
    initial_beta: float,
) -> tuple[float, float]:
    """Filtered intercept and slope at the end of one window.

    Same predict-update as :func:`core.kalman_filter.kalman_filter`, without
    storing the path. Used so a rolling window of fixed length stays cheap.
    """
    q = delta / (1.0 - delta)
    th0 = float(initial_alpha)
    th1 = float(initial_beta)
    p00 = float(initial_state_covariance)
    p11 = float(initial_state_covariance)
    p01 = 0.0
    ve = float(obs_noise_var)
    for i in range(y.shape[0]):
        s00 = p00 + q
        s11 = p11 + q
        s01 = p01
        xi = float(x[i])
        err = float(y[i]) - th0 - xi * th1
        var = s00 + 2.0 * xi * s01 + xi * xi * s11 + ve
        g0 = (s00 + xi * s01) / var
        g1 = (s01 + xi * s11) / var
        th0 += g0 * err
        th1 += g1 * err
        a = 1.0 - g0
        b = -g0 * xi
        c = -g1
        d = 1.0 - g1 * xi
        m00 = a * s00 + b * s01
        m01 = a * s01 + b * s11
        m10 = c * s00 + d * s01
        m11 = c * s01 + d * s11
        n01 = m00 * c + m01 * d
        n10 = m10 * a + m11 * b
        p00 = m00 * a + m01 * b + ve * g0 * g0
        p11 = m10 * c + m11 * d + ve * g1 * g1
        p01 = 0.5 * (n01 + n10) + ve * g0 * g1
    return th0, th1


def residual_zscore(
    log_y: np.ndarray,
    log_x: np.ndarray,
    held_alpha: np.ndarray,
    held_beta: np.ndarray,
    min_history: int,
    z_lookback: int,
) -> np.ndarray:
    """Standardize the residual of a held hedge with a trailing window.

    ``z_t`` uses the residual and its trailing standard deviation through
    ``t`` only. Bars before the first refresh stay at zero.

    Parameters
    ----------
    log_y, log_x, held_alpha, held_beta : np.ndarray
        Aligned series. Shape ``(n,)``.
    min_history : int
        First usable bar is ``min_history - 1``.
    z_lookback : int
        Trailing length, at least 2.

    Returns
    -------
    np.ndarray
        Standardized residual. Shape ``(n,)``.
    """
    y = np.asarray(log_y, dtype=np.float64)
    x = np.asarray(log_x, dtype=np.float64)
    alpha = np.asarray(held_alpha, dtype=np.float64)
    beta = np.asarray(held_beta, dtype=np.float64)
    n_obs = y.shape[0]
    if not (x.shape[0] == alpha.shape[0] == beta.shape[0] == n_obs):
        raise ValueError("Residual inputs must share one length.")
    if z_lookback < 2:
        raise ValueError("z_lookback must be at least 2.")
    residual = y - alpha - beta * x
    zscore = np.zeros(n_obs, dtype=np.float64)
    first = min_history - 1
    if first < 0 or first >= n_obs:
        return zscore
    for t in range(first, n_obs):
        start = max(first, t - z_lookback + 1)
        window = residual[start : t + 1]
        if window.shape[0] < 2:
            continue
        scale = float(np.std(window, ddof=1))
        if scale > 0.0:
            zscore[t] = residual[t] / scale
    return zscore


def choose_horizons(
    net_by_horizon: dict[int, np.ndarray],
    active_by_horizon: dict[int, np.ndarray],
    min_history: int,
    selection_block: int,
    selection_lookback: int,
    min_active_days: int,
    periods_per_year: int,
    risk_free_rate_annual: float,
) -> tuple[np.ndarray, int]:
    """Pick a refresh horizon at the start of each block from past net returns.

    The choice stored on ``[cursor, cursor + block)`` is a function of net
    returns on ``[cursor - lookback, cursor)`` only. Returns at ``cursor``
    are not in that score.

    Parameters
    ----------
    net_by_horizon, active_by_horizon : dict[int, np.ndarray]
        Causal books, one per horizon. Every array has the same length.
    min_history : int
        First bar that can carry a position. Scoring starts this many bars
        after that, so the trailing window is not the flat burn-in.
    selection_block, selection_lookback, min_active_days : int
        Block length, trailing score length, and the minimum in-market days
        required for a horizon to be eligible.
    periods_per_year : int
        Passed to the Sharpe calculation.
    risk_free_rate_annual : float
        Passed to the Sharpe calculation.

    Returns
    -------
    tuple[np.ndarray, int]
        Integer horizon per bar, and the index of the first scored decision.
    """
    if not net_by_horizon:
        raise ValueError("net_by_horizon is empty.")
    horizons = tuple(sorted(net_by_horizon))
    n_obs = int(net_by_horizon[horizons[0]].shape[0])
    for horizon in horizons:
        if horizon not in active_by_horizon:
            raise ValueError(f"Missing active mask for horizon {horizon}.")
        if net_by_horizon[horizon].shape[0] != n_obs:
            raise ValueError("Horizon books must share one length.")
    default = horizons[0]
    chosen = np.full(n_obs, default, dtype=int)
    origin = min_history + selection_lookback
    if origin >= n_obs:
        return chosen, n_obs
    cursor = origin
    while cursor < n_obs:
        train = slice(cursor - selection_lookback, cursor)
        best = _best_horizon(
            net_by_horizon,
            active_by_horizon,
            train,
            min_active_days,
            periods_per_year,
            risk_free_rate_annual,
            default,
        )
        stop = min(n_obs, cursor + selection_block)
        chosen[cursor:stop] = best
        cursor = stop
    return chosen, origin


def run_walk_forward(
    dataset: PriceDataset,
    config: ProjectConfig,
) -> WalkForwardResult:
    """Build the refresh grid and the walk-forward book.

    Parameters
    ----------
    dataset : PriceDataset
        Aligned prices.
    config : ProjectConfig
        Costs, thresholds, the refresh grid, and the fixed training length.

    Returns
    -------
    WalkForwardResult
        One book per horizon, the chosen horizon path, and the stitched backtest.
    """
    y_name = config.y_ticker
    x_name = config.x_ticker
    log_y = dataset.log_prices[y_name].to_numpy(dtype=np.float64)
    log_x = dataset.log_prices[x_name].to_numpy(dtype=np.float64)
    prices_y = dataset.prices[y_name].to_numpy(dtype=np.float64)
    prices_x = dataset.prices[x_name].to_numpy(dtype=np.float64)
    dates = dataset.prices.index
    endpoint_alpha, endpoint_beta = rolling_kalman_endpoint(
        log_y,
        log_x,
        train_window=config.train_window,
        delta=config.delta,
        obs_noise_var=config.obs_noise_var,
        initial_state_covariance=config.initial_state_covariance,
        initial_alpha=config.initial_alpha,
        initial_beta=config.initial_beta,
    )

    books: dict[int, FrozenBook] = {}
    for horizon in config.refit_every_days:
        books[horizon] = _frozen_book(
            horizon,
            log_y,
            log_x,
            prices_y,
            prices_x,
            dates,
            endpoint_alpha,
            endpoint_beta,
            config,
        )
    net = {horizon: book.backtest.net_returns for horizon, book in books.items()}
    active = {
        horizon: np.abs(book.backtest.weight_y) + np.abs(book.backtest.weight_x) > 0.0
        for horizon, book in books.items()
    }
    chosen, origin = choose_horizons(
        net,
        active,
        min_history=config.min_history,
        selection_block=config.selection_block,
        selection_lookback=config.selection_lookback,
        min_active_days=config.min_active_days,
        periods_per_year=config.periods_per_year,
        risk_free_rate_annual=config.risk_free_rate_annual,
    )
    stitched_beta = np.zeros(log_y.shape[0], dtype=np.float64)
    stitched_signal = np.zeros(log_y.shape[0], dtype=np.float64)
    for horizon, book in books.items():
        mask = chosen == horizon
        stitched_beta[mask] = book.held_beta[mask]
        stitched_signal[mask] = book.signals[mask]
    stitched = run_backtest(
        prices_y=prices_y,
        prices_x=prices_x,
        beta=stitched_beta,
        signals=stitched_signal,
        commission_bps=config.commission_bps,
        slippage_bps=config.slippage_bps,
        short_borrow_annual_bps=config.short_borrow_annual_bps,
        periods_per_year=config.periods_per_year,
        dates=dates,
    )
    in_sample_best = _best_on_mask(
        books,
        (dates >= pd.Timestamp(config.in_sample_start))
        & (dates <= pd.Timestamp(config.in_sample_end)),
        config,
    )
    return WalkForwardResult(
        books=books,
        chosen_horizon=chosen,
        backtest=stitched,
        in_sample_best=in_sample_best,
        decision_index=origin,
    )


def _frozen_book(
    horizon: int,
    log_y: np.ndarray,
    log_x: np.ndarray,
    prices_y: np.ndarray,
    prices_x: np.ndarray,
    dates: pd.DatetimeIndex,
    alpha: np.ndarray,
    beta: np.ndarray,
    config: ProjectConfig,
) -> FrozenBook:
    """Hold a rolling-window hedge for ``horizon`` bars and trade its residual."""
    held_alpha = hold_filtered_state(alpha, horizon, config.min_history)
    held_beta = hold_filtered_state(beta, horizon, config.min_history)
    zscore = residual_zscore(
        log_y,
        log_x,
        held_alpha,
        held_beta,
        config.min_history,
        config.z_lookback,
    )
    signals = generate_signals(
        zscore,
        entry_z=config.entry_z,
        exit_z=config.exit_z,
        stop_loss_z=config.stop_loss_z,
    )
    signals[: config.min_history - 1] = 0.0
    backtest = run_backtest(
        prices_y=prices_y,
        prices_x=prices_x,
        beta=held_beta,
        signals=signals,
        commission_bps=config.commission_bps,
        slippage_bps=config.slippage_bps,
        short_borrow_annual_bps=config.short_borrow_annual_bps,
        periods_per_year=config.periods_per_year,
        dates=dates,
    )
    return FrozenBook(
        horizon=horizon,
        held_alpha=held_alpha,
        held_beta=held_beta,
        zscore=zscore,
        signals=signals,
        backtest=backtest,
    )


def _best_horizon(
    net_by_horizon: dict[int, np.ndarray],
    active_by_horizon: dict[int, np.ndarray],
    train: slice,
    min_active_days: int,
    periods_per_year: int,
    risk_free_rate_annual: float,
    default: int,
) -> int:
    """Return the eligible horizon with the highest trailing net Sharpe."""
    ranking: list[tuple[float, int]] = []
    for horizon in sorted(net_by_horizon):
        net = np.asarray(net_by_horizon[horizon], dtype=np.float64)[train]
        active = np.asarray(active_by_horizon[horizon], dtype=bool)[train]
        if int(np.sum(active)) < min_active_days:
            continue
        sharpe = compute_metrics(
            net,
            np.zeros(net.shape[0], dtype=np.float64),
            active,
            periods_per_year,
            risk_free_rate_annual,
        )["sharpe"]
        if not np.isfinite(sharpe):
            continue
        ranking.append((float(sharpe), horizon))
    if not ranking:
        return default
    ranking.sort(key=lambda item: (-item[0], item[1]))
    return ranking[0][1]


def _best_on_mask(
    books: dict[int, FrozenBook],
    mask: np.ndarray,
    config: ProjectConfig,
) -> int:
    """Highest net Sharpe on ``mask``. Ties prefer the shorter horizon."""
    net = {horizon: book.backtest.net_returns for horizon, book in books.items()}
    active = {
        horizon: np.abs(book.backtest.weight_y) + np.abs(book.backtest.weight_x) > 0.0
        for horizon, book in books.items()
    }
    default = min(books)
    if not np.any(mask):
        return default
    sliced_net = {horizon: values[mask] for horizon, values in net.items()}
    sliced_active = {horizon: values[mask] for horizon, values in active.items()}
    return _best_horizon(
        sliced_net,
        sliced_active,
        slice(None),
        config.min_active_days,
        config.periods_per_year,
        config.risk_free_rate_annual,
        default,
    )
