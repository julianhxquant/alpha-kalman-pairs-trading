# Usage guide

The repository is a pure-Python study of a causal Kalman hedge on one ETF pair.
There are no notebooks. Every threshold, ticker, date, noise parameter, and
cost is read from `01_code/config.yaml`.

The numbered directories are the pipeline, in order:

| Directory | Role |
| --- | --- |
| `00_data/` | Inputs. `raw/` holds the adjusted closes downloaded from Yahoo Finance. `processed/` holds the aligned in-sample and out-of-sample levels and log prices. |
| `01_code/` | Configuration, library, scripts, and tests. |
| `02_output/` | Results. `tables/` holds CSV and LaTeX fragments. `figures/` holds the PDF and PNG charts. |
| `03_temp/` | Scratch space. The directory is kept; its contents are gitignored. |
| `04_guide/` | This note, the LaTeX write-up, and the bibliography. |

Run everything from the repository root so the relative paths resolve.

```bash
python -m pip install -r requirements.txt
python 01_code/main.py
python -m pytest 01_code/tests -q
```

`main.py` downloads the pair, writes the data panels, runs the in-sample
cointegration tests, filters the hedge through the full window, backtests the
lagged signal, and exports tables and figures.

The two scripts do the same jobs on their own:

```bash
python 01_code/scripts/01_run_cointegration.py
python 01_code/scripts/02_generate_plots.py
```

The cointegration script stops after the statistical tables. The plot script
refits the strategy and writes only the figures.

## What the backtest is allowed to know

The signal dated \(t\) is a function of prices up to the close of \(t\). The
weights that earn the simple return from \(t-1\) to \(t\) use the signal and
the filtered hedge from \(t-1\).
The cumulative-wealth figure compounds those weighted returns separately in
the in-sample window and in the out-of-sample window. Each panel starts again
at one dollar. The hedge state is not restarted between the panels. Cointegration statistics are computed on the
in-sample window only. The out-of-sample window continues the same recursion;
it does not refit a static hedge on out-of-sample prices.

The walk-forward is a second book, kept next to the daily Kalman. At each
refresh it re-estimates the hedge on the last `train_window` bars only, then
holds that hedge for a fixed number of bars. The window slides and does not
grow. It re-selects the holding period at the start of each block from the
trailing net Sharpe of the candidates in `config.yaml`. The score for a
block ends the day before the block starts.
`02_output/tables/walk_forward_grid.csv` is the full grid. The in-sample
winner is marked there. The stitched path is the one that simulates a live
choice, and it is plotted against the daily Kalman in
`02_output/figures/walk_forward_pnl`.

```bash
python 01_code/scripts/03_screen_energy_pairs.py
```

That script screens every unordered pair among the names in `screen.tickers`.
Both orientations are estimated. The direction kept for a pair is the one
with the higher in-sample net Sharpe of the one-day refresh on the last
`train_window` bars. Out-of-sample wealth is reported and is not used to
choose the direction. The table is `02_output/tables/energy_pair_screen.csv`.
A row is marked `passes_both` when net wealth finishes above 1 in both
windows and each window has at least 20 days in the market.

`01_code/tests/test_kalman_and_bias.py` checks three facts:

- the filter matches a hand-computed update, including
  \(Q = \delta/(1-\delta) I_2\), and it recovers a known intercept and slope
  on synthetic cointegrated data;
- replacing prices, and replacing signals, after date \(t\) leaves the state,
  the signal, and the book at \(t\) unchanged;
- on any day with positive turnover, net return is strictly below gross
  return. The same is true on days that are in the market with no rebalance,
  because the short borrow still accrues.

## Research note

The note reads the tables and figures that `main.py` has already written.
From `04_guide/`:

```bash
pdflatex research_note
bibtex research_note
pdflatex research_note
pdflatex research_note
```

Paths inside the note are relative to `04_guide/`. Compiling from another
directory will not find `../02_output/`.
