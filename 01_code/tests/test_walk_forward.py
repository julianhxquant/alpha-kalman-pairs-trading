"""Walk-forward refresh horizon: the choice at a date ignores later prices."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from core.data_loader import load_config  # noqa: E402
from core.kalman_filter import kalman_filter  # noqa: E402
from core.walk_forward import (  # noqa: E402
    choose_horizons,
    hold_filtered_state,
    residual_zscore,
    run_walk_forward,
)
from core.data_loader import PriceDataset  # noqa: E402


def test_held_hedge_is_constant_between_refreshes() -> None:
    """A refresh of 5 bars repeats the filtered value and does not look ahead."""
    values = np.arange(20, dtype=np.float64)
    held = hold_filtered_state(values, refresh_every=5, min_history=4)
    assert held[:3].tolist() == [0.0, 0.0, 0.0]
    assert np.all(held[3:8] == values[3])
    assert np.all(held[8:13] == values[8])
    assert held[13] == values[13]


def test_frozen_residual_ignores_later_prices() -> None:
    """Prices after t do not change the held hedge or z at t."""
    rng = np.random.default_rng(4)
    n_obs = 180
    x = np.cumsum(rng.normal(0.0, 0.01, n_obs)) + 4.0
    beta = 0.7
    y = 0.2 + beta * x + rng.normal(0.0, 0.01, n_obs)
    cut = 120
    filtered = kalman_filter(y, x, 1e-5, 1e-4, 1.0, 0.0, 0.0)
    held_beta = hold_filtered_state(filtered.beta, 10, 40)
    zscore = residual_zscore(y, x, np.zeros(n_obs), held_beta, 40, 20)

    y_future = y.copy()
    x_future = x.copy()
    y_future[cut + 1 :] += 2.0
    x_future[cut + 1 :] += 2.0
    filtered_future = kalman_filter(y_future, x_future, 1e-5, 1e-4, 1.0, 0.0, 0.0)
    held_future = hold_filtered_state(filtered_future.beta, 10, 40)
    z_future = residual_zscore(y_future, x_future, np.zeros(n_obs), held_future, 40, 20)
    np.testing.assert_allclose(held_future[: cut + 1], held_beta[: cut + 1])
    np.testing.assert_allclose(z_future[: cut + 1], zscore[: cut + 1])


def test_horizon_choice_ignores_future_returns() -> None:
    """The horizon on a block is unchanged when later net returns are wiped out."""
    n_obs = 80
    min_history = 10
    lookback = 20
    net_daily = np.zeros(n_obs)
    net_slow = np.zeros(n_obs)
    net_daily[10:30] = 0.01
    net_slow[10:30] = -0.01
    net_daily[30:] = -0.02
    net_slow[30:] = 0.02
    active = np.ones(n_obs, dtype=bool)
    active[:10] = False
    kwargs = dict(
        min_history=min_history,
        selection_block=10,
        selection_lookback=lookback,
        min_active_days=5,
        periods_per_year=252,
        risk_free_rate_annual=0.0,
    )
    chosen, origin = choose_horizons(
        {1: net_daily, 5: net_slow},
        {1: active, 5: active},
        **kwargs,
    )
    wiped_daily = net_daily.copy()
    wiped_slow = net_slow.copy()
    wiped_daily[origin:] = 0.0
    wiped_slow[origin:] = 0.0
    chosen_wiped, origin_wiped = choose_horizons(
        {1: wiped_daily, 5: wiped_slow},
        {1: active, 5: active},
        **kwargs,
    )
    assert origin == min_history + lookback
    assert origin_wiped == origin
    np.testing.assert_array_equal(chosen[: origin + 10], chosen_wiped[: origin + 10])
    assert chosen[origin] == 1


def test_walk_forward_on_config_does_not_read_the_future() -> None:
    """Mutating prices after the first decision leaves the chosen horizon there."""
    config = load_config()
    rng = np.random.default_rng(8)
    n_obs = config.min_history + config.selection_lookback + config.selection_block + 5
    x = np.cumsum(rng.normal(0.0, 0.01, n_obs)) + 4.0
    y = 0.3 + 0.8 * x + rng.normal(0.0, 0.02, n_obs)
    dates = pd.bdate_range("2018-01-02", periods=n_obs)
    prices = pd.DataFrame({"XOM": np.exp(y), "BZ=F": np.exp(x)}, index=dates)
    logs = np.log(prices)
    dataset = PriceDataset(
        prices=prices,
        log_prices=logs,
        in_sample_prices=prices.iloc[: config.min_history],
        out_of_sample_prices=prices.iloc[config.min_history :],
        in_sample_log_prices=logs.iloc[: config.min_history],
        out_of_sample_log_prices=logs.iloc[config.min_history :],
    )
    from core.kalman_filter import kalman_filter as filt

    # The config tickers are XOM and BZ=F, which match the columns above.
    kalman = filt(
        logs["XOM"].to_numpy(),
        logs["BZ=F"].to_numpy(),
        config.delta,
        config.obs_noise_var,
        config.initial_state_covariance,
        config.initial_alpha,
        config.initial_beta,
    )
    base = run_walk_forward(dataset, config, kalman)
    cut = base.decision_index
    shocked = prices.copy()
    shocked.iloc[cut + 1 :] *= 1.5
    shocked_logs = np.log(shocked)
    shocked_set = PriceDataset(
        prices=shocked,
        log_prices=shocked_logs,
        in_sample_prices=shocked.iloc[: config.min_history],
        out_of_sample_prices=shocked.iloc[config.min_history :],
        in_sample_log_prices=shocked_logs.iloc[: config.min_history],
        out_of_sample_log_prices=shocked_logs.iloc[config.min_history :],
    )
    shocked_kalman = filt(
        shocked_logs["XOM"].to_numpy(),
        shocked_logs["BZ=F"].to_numpy(),
        config.delta,
        config.obs_noise_var,
        config.initial_state_covariance,
        config.initial_alpha,
        config.initial_beta,
    )
    bumped = run_walk_forward(shocked_set, config, shocked_kalman)
    np.testing.assert_array_equal(
        base.chosen_horizon[: cut + 1],
        bumped.chosen_horizon[: cut + 1],
    )
