# Manuscript reproduction — figures and tables of the methods paper

These scripts rebuild every table and figure of *Beyond model selection: an
identifiability framework for reliable fractional creep inversion* (methods paper,
prepared for Mathematical Geosciences). All of them work in the dimensionless
amplitude share of the strain rise, so the four records are compared inside one
box, \(A_0\in[-2,2]\) and \(A_1,A_2\in[0,2]\), with the order
\(\alpha\in[0.05,10]\) and the retardation rate \(\lambda\in[10^{-6},10^{6}]\).

## Scripts

| Script | Produces | Runtime |
|---|---|---|
| `audit_tables.py` | Table 1 inputs, Table 2 (`mgs_table2_fits.csv`), Table 3 (`mgs_table3_aic_conventions.csv`), Table 4-decorrelated (`mgs_table4_decorrelated.csv`) | ~20 s |
| `audit_cap_trunc.py` | Table 4 (`mgs_table4_alpha_cap.csv`), Table 5 (`mgs_table5_truncation.csv`) | ~1 min |
| `make_fig_profile.py` | Figure 2 (`fig_alpha_profile.pdf/png`) | seconds |
| `make_figs.py` | Figures 1 and 3 (`fig_records`, `fig_fits`) | seconds |
| `make_fig_aic.py` | Figure 4 (`fig_aic`) | seconds |

Table 6 is produced by `experiment_d/make_table.py`.

## Inputs

- `tables/fits_share.json` — the converged fits in the share parameterisation.
  Every statistic in Tables 2–5 is computed from this one set of estimates, so the
  tables cannot disagree with each other.
- `tables/alpha_profile_share.csv` — the profile of the objective in the order for
  the four records, from which the intervals quoted in the text are read.
- `data/<Record>/timeseries_clean.csv` — the records (see `data/README.md`).

The CSV files in `tables/` are the outputs behind the published tables; running
the scripts overwrites them, and the results are byte-identical to the archived
copies for Tables 2–5 on a full data set.

## Running

```bash
cd manuscript
python audit_tables.py        # writes into tables/
python audit_cap_trunc.py     # needs tables/fits_share.json; imports audit_tables
python make_fig_profile.py
python make_figs.py
python make_fig_aic.py
```

Paths: data come from `../data` or from `$env:CREEP_DATA_ROOT`; table outputs go
to `tables/` or `$env:MGS_TABLES`; figures go to `figures/` or `$env:MGS_FIGURES`.

The Baijiabao series is NCDC-restricted and is not redistributed here, so the
Baijiabao rows of Tables 2–5 require the file described in `data/README.md`.
Without it the scripts fail on the missing incomparable input rather than silently
reporting a three-record table.

## What each table contains

- **Table 1** — record inventory: sample size, span, sampling interval, median
  spacing, longest gap.
- **Table 2** — full-sample fits of the three-term model: coefficients, order,
  rate, \(R^2\), lag-one residual autocorrelation, \(\Delta\)AIC against the
  linear alternative.
- **Table 3** — the same \(\Delta\)AIC under four likelihood and sampling
  conventions, which is what makes the sign of the comparison convention-dependent.
- **Table 4** — the order recovered when its upper bound is tightened from 10 to
  2, showing which records are pinned by the bound and which are interior.
- **Table 5** — the order and the information criterion when the longest record is
  truncated to the first autocorrelation crossing and beyond.
