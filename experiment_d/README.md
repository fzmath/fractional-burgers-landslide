# Experiment D — recovering a known order from synthetic series

This folder holds the synthetic-identification experiment behind Section 3.6,
Section 4.4 and Table 6 of the methods paper. The purpose is to separate three
things that the observational records confound: the sampling grid, the noise
scale, and the error structure. One truth is inverted under four designs and one
control, so any difference in the outcome is attributable to the design.

## Truth

\[
y(\tau)=\frac{0.6\,(1-e^{-2\tau})}{1-e^{-2}}+0.4\,\tau^{\alpha^*},
\qquad \tau=\frac{t-t_{\min}}{t_{\max}-t_{\min}},
\]

with \(A_0=0\), \(A_1=0.6\), \(A_2=0.4\), \(\lambda=2\), so that \(y(0)=0\) and
\(y(1)=1\). Both terms carry curvature and every coefficient sits strictly inside
the box, so the truth is not pinned to a bound. The order takes
\(\alpha^*\in\{1.2,\,2.5,\,4.5\}\).

## Designs

Only the design changes between blocks; the truth is identical.

| Design | \(n\) | noise scale \(\sigma\) | error structure |
|---|---|---|---|
| Uniform grid (control) | 4000 | 0.002 | white |
| Gilman | 62 | 0.1079 | white |
| Gradenbach | 6746 | 0.0290 | white, and moving-block resample (\(L=205\) epochs) |
| Achoma | 45 | 0.0419 | white |
| Baijiabao | 2238 | 0.0565 | white, and moving-block resample (\(L=76\) epochs) |

The sampling grid of each design is the record's own \(t\). The noise scale is the
residual standard deviation of that record's M3 fit in dimensionless strain
(\(n-5\) denominator). The block designs resample that record's own M3 residuals
with a moving block of the length fixed in Section 4.3, rescaled to the same
standard deviation, so the marginal variance is identical to the white case and
only the dependence differs. Coefficients of the M3 fits are in
`fits_share.json`.

A sixth block repeats the Achoma grid and noise scale with the amplitude split of
the Achoma fit itself (\(A_1=0.34\), \(A_2=0.58\), \(\lambda\to0\), i.e. a nearly
linear baseline below a tail-dominated power term). It is produced by
`syn_shape_achoma.py`.

## Inversion protocol

Identical to the one used on the records:

- order grid: 120 points on \([0.05,10]\), step 0.0836;
- retardation grid: 41 points on \([10^{-6},10^{6}]\), 0.3 decade, refined per
  order by golden section;
- amplitude vector solved as a bounded linear least-squares problem on the box
  \(A_0\in[-2,2]\), \(A_1,A_2\in[0,2]\), enumerating the seven feasible faces in
  closed form;
- the order then refined continuously with bounded `least_squares` from the grid
  optimum;
- 95 per cent profile interval from \(\mathrm{RSS}\le \mathrm{RSS}_{\min}
  +3.841\,\hat\sigma^2\), resolved on a local fine grid of 81 points (step 0.0125)
  around the estimate, with the coarse-grid hull used when the local window does
  not bracket both crossings.

60 replicates per cell, master seed 20261206 (4242 for the tail-heavy block).
Runtime is about 24 minutes for the full grid on a laptop; a single profile takes
about 1 s at \(n=6746\) and 0.65 s at \(n=45\).

## Files

| File | Content |
|---|---|
| `synthetic_recovery.py` | main experiment: all designs, white and block errors, control |
| `syn_shape_achoma.py` | tail-heavy sensitivity block on the Achoma grid |
| `make_table.py` | builds `tab_synthetic.tex` (Table 6 of the paper) from the two result files |
| `fits_share.json` | M3 coefficients of the four records (dimensionless) |
| `results/synthetic_recovery.csv` | one row per replicate: site, mode, \(n\), \(\sigma\), \(\alpha^*\), \(\hat\alpha\), interval, width, coverage flag |
| `results/synthetic_summary.csv` | per-cell median, 10th and 90th percentiles, median width, coverage |
| `results/syn_shape_achoma.csv` | per-replicate output of the tail-heavy block |
| `forecast/` | time to a further rise on the fitted records (Sect. 5.3, Tables 7-9, Fig. 5); see `forecast/README.md` |
| `bounds/` | the admissible box of Sect. 4.3: Table 4 (order bound), Table 5 (one bound moved at a time) and Fig. 4 (profiles); see `bounds/README.md` |

## Reproducing

```bash
# from the repository root
python experiment_d/synthetic_recovery.py            # full grid, ~24 min
python experiment_d/syn_shape_achoma.py              # tail-heavy block, ~3 min
python experiment_d/make_table.py                    # Table 6 as LaTeX
```

Data are read from `data/<Record>/timeseries_clean.csv`, or from
`$env:CREEP_DATA_ROOT/<Record>/timeseries_clean.csv` if that variable is set.
Output goes to `experiment_d/results`, or to `$env:SYN_OUT` if set.

The **Baijiabao** series is covered by an NCDC data-use agreement and is not
redistributed here (see `data/README.md`). Without it the script prints a skip
notice and runs the other four designs; the Baijiabao rows of Table 6 then cannot
be reproduced. Note that because the four designs share one random-number stream,
removing a design from the run changes the draws of every design that follows it,
so partial runs do not reproduce the published numbers cell by cell — run the full
set to check `results/`.

## What the archived results show

- The estimator is sound: on the uniform grid the order is returned at 1.22, 2.50
  and 4.50, and the nominal interval covers the truth in 60, 56 and 58 of 60
  replicates.
- 62 epochs (Gilman) leave the order unidentifiable under white noise: the
  interval spans the box (width 9.95) and coverage is nominal only because such an
  interval cannot miss.
- 6746 epochs (Gradenbach) recover the order under white noise (widths 5.03, 1.21
  and 0.51, coverage 0.97–0.98), but the same grid and the same marginal variance
  with block-resampled errors collapse the interval: coverage falls to 0.45, 0.10
  and 0.07 while the median estimate stays near the truth. The uncertainty
  statement, not the point estimate, is what fails.
- 45 epochs (Achoma) do not pin the order with the shared truth (width 6.96); with
  the record's own tail-heavy amplitude split the width narrows to 3.01, matching
  the interval computed from the record itself. Identification there rests on the
  shape of the rise, the 45 points and white residuals together.
