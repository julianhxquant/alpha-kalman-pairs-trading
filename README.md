# alpha-kalman-pairs-trading

Causal Kalman hedge for a single ETF pair. The study estimates a time-varying
intercept and slope on log prices, turns the standardized one-step forecast
error into a hysteresis position, and trades that position on the next bar.

Repository: [github.com/julianhxquant/alpha-kalman-pairs-trading](https://github.com/julianhxquant/alpha-kalman-pairs-trading)

This is research code. It is not a trading system and it is not a recommendation.

## Layout

```text
00_data/        raw adjusted closes and processed sample splits
01_code/        config.yaml, library, scripts, tests
02_output/      tables and figures
03_temp/        scratch directory (contents ignored)
04_guide/       usage guide, LaTeX note, bibliography
```

Parameters live in `01_code/config.yaml`. The default pair is XOM against Brent (`BZ=F`),
with an in-sample window from 2018-01-01 through 2022-12-31 and an
out-of-sample window from 2023-01-01 through 2026-10-31.

## Run

From the repository root:

```bash
python -m pip install -r requirements.txt
python 01_code/main.py
python -m pytest 01_code/tests -q
python 01_code/scripts/03_screen_energy_pairs.py
```

The last command screens every pair among the energy names in
`screen.tickers`. It does not replace the XOM--Brent study.

`01_code/main.py` writes `00_data/`, `02_output/tables/`, and
`02_output/figures/`. The note in `04_guide/research_note.tex` includes those
artifacts. See `04_guide/usage_guide.md` for the directory convention, the
execution lag, and how to compile the note.

## Execution rule

A signal computed at the close of bar \(t\) uses prices through \(t\) only.
The backtest holds that signal, and the filtered hedge known at \(t\), over
the following bar. In-sample cointegration results are not re-estimated out
of sample.
