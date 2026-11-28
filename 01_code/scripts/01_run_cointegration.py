"""Export in-sample cointegration tables to ``02_output/tables``.

Run from the repository root::

    python 01_code/scripts/01_run_cointegration.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from core import configure_logging  # noqa: E402
from core.cointegration import CointegrationReport, run_cointegration_analysis  # noqa: E402
from core.data_loader import ProjectConfig, load_config, prepare_price_dataset, repo_root  # noqa: E402
from core.metrics import write_csv_and_tex  # noqa: E402


def export_cointegration_tables(report: CointegrationReport, output_dir: Path) -> None:
    """Write ADF, Engle-Granger, Johansen, and half-life tables.

    Parameters
    ----------
    report : CointegrationReport
        In-sample diagnostics.
    output_dir : Path
        Directory for the ``.csv`` and ``.tex`` pairs.
    """
    write_csv_and_tex(report.adf, _tex_adf(report.adf), output_dir, "adf_tests")
    write_csv_and_tex(
        report.engle_granger,
        _tex_named(
            report.engle_granger,
            {
                "statistic": "%.3f",
                "p_value": "%.4f",
                "crit_1pct": "%.3f",
                "crit_5pct": "%.3f",
                "crit_10pct": "%.3f",
                "static_alpha": "%.4f",
                "static_beta": "%.4f",
                "n_obs": "%.0f",
            },
            [r"$t$", r"$p$-value", r"1\%", r"5\%", r"10\%", r"$\alpha$", r"$\beta$", r"$N$"],
        ),
        output_dir,
        "engle_granger",
    )
    write_csv_and_tex(
        report.johansen,
        _tex_named(
            report.johansen,
            {
                "trace_null": "s",
                "eigenvalue": "%.4f",
                "trace_stat": "%.3f",
                "trace_cv_90": "%.3f",
                "trace_cv_95": "%.3f",
                "trace_cv_99": "%.3f",
                "trace_reject": "s",
                "max_eig_null": "s",
                "max_eig_stat": "%.3f",
                "max_eig_cv_90": "%.3f",
                "max_eig_cv_95": "%.3f",
                "max_eig_cv_99": "%.3f",
                "max_eig_reject": "s",
            },
            [
                r"Trace $H_0$",
                r"Eig.",
                "Trace",
                r"90\%",
                r"95\%",
                r"99\%",
                "Reject",
                r"Max $H_0$",
                "Max",
                r"90\%",
                r"95\%",
                r"99\%",
                "Reject",
            ],
        ),
        output_dir,
        "johansen",
    )
    write_csv_and_tex(
        report.ornstein_uhlenbeck,
        _tex_named(
            report.ornstein_uhlenbeck,
            {
                "static_alpha": "%.4f",
                "static_beta": "%.4f",
                "lambda": "%.6f",
                "lambda_se": "%.6f",
                "lambda_t": "%.3f",
                "ar1_phi": "%.4f",
                "half_life_bars": "%.2f",
                "r_squared": "%.4f",
                "n_obs": "%.0f",
                "johansen_loading_y": "%.4f",
                "johansen_loading_x": "%.4f",
            },
            [
                r"$\alpha$",
                r"$\beta$",
                r"$\lambda$",
                "s.e.",
                r"$t(\lambda)$",
                r"$\phi$",
                "Half-life",
                r"$R^2$",
                r"$N$",
                r"$c_y$",
                r"$c_x$",
            ],
        ),
        output_dir,
        "ou_half_life",
    )


def export_parameter_table(config: ProjectConfig, output_dir: Path) -> None:
    """Write the study design so the note and the YAML cannot diverge silently.

    Parameters
    ----------
    config : ProjectConfig
        Validated configuration.
    output_dir : Path
        Destination directory.
    """
    rows = [
        ("y", config.y_ticker),
        ("x", config.x_ticker),
        ("in_sample_start", config.in_sample_start),
        ("in_sample_end", config.in_sample_end),
        ("out_of_sample_start", config.out_of_sample_start),
        ("out_of_sample_end", config.out_of_sample_end),
        ("delta", f"{config.delta:.8g}"),
        ("obs_noise_var", f"{config.obs_noise_var:.8g}"),
        ("initial_state_covariance", f"{config.initial_state_covariance:.8g}"),
        ("initial_alpha", f"{config.initial_alpha:.8g}"),
        ("initial_beta", f"{config.initial_beta:.8g}"),
        ("entry_z", f"{config.entry_z:.4g}"),
        ("exit_z", f"{config.exit_z:.4g}"),
        ("stop_loss_z", f"{config.stop_loss_z:.4g}"),
        ("commission_bps", f"{config.commission_bps:.4g}"),
        ("slippage_bps", f"{config.slippage_bps:.4g}"),
        ("short_borrow_annual_bps", f"{config.short_borrow_annual_bps:.4g}"),
        ("periods_per_year", str(config.periods_per_year)),
        ("risk_free_rate_annual", f"{config.risk_free_rate_annual:.4g}"),
        ("adf_regression", config.adf_regression),
        ("adf_autolag", config.adf_autolag),
        ("johansen_det_order", str(config.johansen_det_order)),
        ("johansen_k_ar_diff", str(config.johansen_k_ar_diff)),
        ("significance", f"{config.significance:.2f}"),
        ("refit_every_days", ",".join(str(item) for item in config.refit_every_days)),
        ("min_history", str(config.min_history)),
        ("train_window", str(config.train_window)),
        ("z_lookback", str(config.z_lookback)),
        ("selection_block", str(config.selection_block)),
        ("selection_lookback", str(config.selection_lookback)),
        ("min_active_days", str(config.min_active_days)),
    ]
    frame = pd.DataFrame(rows, columns=["parameter", "value"])
    tex_rows = [[_escape(name), _escape(value)] for name, value in rows]
    write_csv_and_tex(frame, _tabular(["Parameter", "Value"], tex_rows), output_dir, "parameters")


def export_walk_forward_grid(frame: pd.DataFrame, output_dir: Path) -> None:
    """Write the refresh-horizon grid, including which horizon won in sample.

    Parameters
    ----------
    frame : pd.DataFrame
        One row per horizon. Numeric performance is the net book.
    output_dir : Path
        Destination directory.
    """
    formats = {
        "refit_every_days": "%.0f",
        "in_sample_ann_return": "%.4f",
        "in_sample_sharpe": "%.3f",
        "in_sample_terminal_wealth": "%.4f",
        "in_sample_active": "%.0f",
        "out_of_sample_ann_return": "%.4f",
        "out_of_sample_sharpe": "%.3f",
        "out_of_sample_terminal_wealth": "%.4f",
        "out_of_sample_active": "%.0f",
        "chosen_in_sample": "s",
        "walk_forward_days": "%.0f",
    }
    headers = [
        r"Every",
        r"IS ann.",
        r"IS Sharpe",
        r"IS wealth",
        r"IS active",
        r"OOS ann.",
        r"OOS Sharpe",
        r"OOS wealth",
        r"OOS active",
        r"IS best",
        r"WF days",
    ]
    write_csv_and_tex(frame, _tex_named(frame, formats, headers), output_dir, "walk_forward_grid")


def export_performance_table(frame: pd.DataFrame, output_dir: Path) -> None:
    """Write gross and net performance for each sample.

    Parameters
    ----------
    frame : pd.DataFrame
        Output of :func:`core.metrics.build_performance_table`.
    output_dir : Path
        Destination directory.
    """
    formats = {
        "sample": "s",
        "book": "s",
        "annualized_return": "%.4f",
        "annualized_volatility": "%.4f",
        "sharpe": "%.3f",
        "sortino": "%.3f",
        "calmar": "%.3f",
        "max_drawdown": "%.4f",
        "profit_factor": "%.3f",
        "win_rate": "%.4f",
        "avg_daily_turnover": "%.4f",
        "n_obs": "%.0f",
        "n_active": "%.0f",
    }
    shown = frame.copy()
    shown["sample"] = shown["sample"].replace(
        {"in_sample": "In sample", "out_of_sample": "Out of sample"}
    )
    headers = [
        "Sample",
        "Book",
        "Ann. return",
        "Ann. vol.",
        "Sharpe",
        "Sortino",
        "Calmar",
        "Max DD",
        "Profit factor",
        "Win rate",
        "Turnover",
        r"$N$",
        "Active",
    ]
    write_csv_and_tex(
        shown,
        _tex_named(shown, formats, headers),
        output_dir,
        "performance_metrics",
    )


def _tex_adf(frame: pd.DataFrame) -> str:
    """Booktabs fragment for the ADF table."""
    formats = {
        "series": "s",
        "adf_statistic": "%.3f",
        "p_value": "%.4f",
        "used_lag": "%.0f",
        "n_obs": "%.0f",
        "crit_1pct": "%.3f",
        "crit_5pct": "%.3f",
        "crit_10pct": "%.3f",
        "unit_root_at_significance": "s",
    }
    headers = [
        "Series",
        "ADF",
        r"$p$-value",
        "Lags",
        r"$N$",
        r"1\%",
        r"5\%",
        r"10\%",
        "Unit root",
    ]
    return _tex_named(frame, formats, headers)


def _tex_named(
    frame: pd.DataFrame,
    formats: dict[str, str],
    headers: list[str] | None = None,
) -> str:
    """Format ``frame`` with a per-column printf code. ``s`` means text.

    ``headers`` is already valid LaTeX. When omitted, column names are escaped.
    """
    if headers is None:
        headers = [_escape(str(column)) for column in frame.columns]
    if len(headers) != len(frame.columns):
        raise ValueError("LaTeX header count does not match the table.")
    rows: list[list[str]] = []
    for _, record in frame.iterrows():
        rendered = []
        for column in frame.columns:
            rendered.append(
                _format_cell(record[column], formats.get(str(column), "%.6g"), str(column))
            )
        rows.append(rendered)
    return _tabular(headers, rows)


def _tabular(headers: list[str], rows: list[list[str]]) -> str:
    """Return a booktabs ``tabular``. The first column is left-aligned."""
    spec = "l" + "r" * (len(headers) - 1)
    lines = [
        f"\\begin{{tabular}}{{{spec}}}",
        "\\toprule",
        " & ".join(headers) + r" \\",
        "\\midrule",
    ]
    for row in rows:
        lines.append(" & ".join(row) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    return "\n".join(lines)


def _format_cell(value: object, fmt: str, column: str) -> str:
    """Render one cell. Non-finite ratios become ``n/a`` or LaTeX infinity."""
    if fmt == "s":
        return _escape(str(value))
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return _escape(str(value))
    if np.isnan(number):
        return "n/a"
    if np.isposinf(number):
        return r"$\infty$"
    if np.isneginf(number):
        return r"$-\infty$"
    if column == "p_value" and 0.0 < number < 5e-5:
        return r"$<0.0001$"
    return fmt % number


def _escape(text: str) -> str:
    """Escape characters that would break a LaTeX tabular cell."""
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
    }
    out = text
    for old, new in replacements.items():
        out = out.replace(old, new)
    return out


def main() -> None:
    """Download prices and write the statistical-validation tables."""
    configure_logging()
    config = load_config()
    dataset = prepare_price_dataset(config)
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
    output_dir = repo_root() / "02_output" / "tables"
    export_parameter_table(config, output_dir)
    export_cointegration_tables(report, output_dir)


if __name__ == "__main__":
    main()
