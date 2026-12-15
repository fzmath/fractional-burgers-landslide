# `experiment_d/bounds` — the admissible box behind Section 4.3

The order is estimated under a bounded box. Table 4 moves the upper bound on the
order, Table 5 moves the other bounds one at a time, and Fig. 4 plots the profile of
the residual sum of squares over the order with the box drawn on the same axis. This
folder holds the scripts and the archived output for those three items.

| File | Content |
|---|---|
| `bound_matrix.py` | Table 5: order re-estimated with one bound of the box moved at a time |
| `bound_matrix.csv` | Table 5 as computed: `alpha_hat`, the three coefficients, `lam`, `rss3`, `rss1`, `dAIC`, and which of the moved bounds is active |
| `box_sensitivity.py` | the earlier two-at-a-time sweep: shares widened to 4 and tightened to 1 and to 0.5, retardation range narrowed |
| `box_sensitivity.csv` | that sweep as computed, same columns as above |
| `replot_profile.py` | Fig. 4: four profiles from `alpha_profile_share.csv`, cut at 3.841 in units of the residual variance of the fractional model |
| `alpha_profile_share.csv` | the profile behind Fig. 4: `site`, `alpha`, `rss`, `lam` on a 120-point order grid and a 61-point rate grid |
| `mgs_table4_alpha_cap.csv` | Table 4: the same records under alpha bounds 2, 3, 5 and 10 |

## Protocol

Same grid-and-refine inversion as the rest of the audit: a 120-point order grid and a
61-point retardation grid, bounded least squares for the three coefficients on every
node (BVLS where the ordinary solution leaves the box), then `least_squares`
refinement from the grid optimum. The bound on the order is left at 10 throughout.
The linear baseline is fitted **once per record with its own bounds**, [0, 2] on the
slope, and that fit enters every row: the audit asks what a bound on the creep model
does to the comparison, so the comparison itself is held fixed.

## What the box does

Nine moves, of which six leave the order alone:

- the offset interval narrowed from $[-2,2]$ to $[-0.5,0.5]$: no change;
- the shares widened to four or tightened to one: no change to the third decimal;
- the upper end of the retardation range brought down to $10^{3}$: no change.

The retardation is the one bound that is active in the fit and nearly inert in the
estimate. Gradenbach and Achoma both finish at $\lambda=10^{-6}$, the lower edge, so
the bound binds; raising that edge to $10^{-3}$ costs the order 0.005 and to
$10^{-2}$ costs 0.05, and no verdict moves.

Capping the shares below the recorded rise is the move that changes the order, and
it binds the coefficient whose estimate exceeds one half:

| Record | coefficient above 0.5 | capped at 0.5 | $\Delta\hat\alpha$ | RSS |
|---|---|---|---|---|
| Gilman | $A_2=0.561$ | 0.500 | $+0.03$ | 0.6632 → 0.6633 |
| Gradenbach | $A_1=0.832$ | 0.500 | $-3.50$ | 5.688 → 5.823 |
| Achoma | $A_2=0.580$ | 0.500 | $+0.86$ | 0.0701 → 0.0737 |
| Baijiabao | $A_1=0.741$ | 0.500 | $-0.11$ | 7.121 → 8.142 |

Capping the other coefficient alone returns the box value to the third decimal on all
four records.

The criterion is nearly immune to the same moves: $\Delta$AIC goes from $-3079$ to
$-2921$ on Gradenbach and from $-77$ to $-75$ on Achoma. On Baijiabao the cap lifts
the residual sum of squares above that of the straight line, 8.142 against 7.326, and
$\Delta$AIC turns positive, $-57.7$ to $+242$. Where the order can absorb the cap the
fit deteriorates by 2–5 per cent and the criterion stays; where it cannot it
deteriorates by 14 per cent and the criterion follows.

## Correction relative to v1.6.0

The `dAIC` column archived with v1.6.0 was computed with the share bounds applied to
the linear baseline as well, so that capping the shares also capped the straight
line's slope, inflated its residual scale and drove the criterion far negative
(Gilman $-24.9$, Gradenbach $-18293$, Baijiabao $-4801$). Those rows were an artefact
of the comparison, not of the fit. `box_sensitivity.csv` and `bound_matrix.csv` here
are recomputed with the baseline held fixed; the `alpha_hat` and `rss` columns are
unchanged.

## Reproducing

```bash
# from the repository root
python experiment_d/bounds/bound_matrix.py       # Table 5, about 14 minutes
python experiment_d/bounds/box_sensitivity.py   # the two-at-a-time sweep, about 6 minutes
python experiment_d/bounds/replot_profile.py    # Fig. 4, seconds
```

Records are read from `$env:CREEP_DATA_ROOT/<Record>/timeseries_clean.csv` when that
variable is set, and from `G:/2026分数阶/<Record>/...` otherwise. Output goes beside
the script, or to `$env:BOUNDS_OUT` if set. The **Baijiabao** series is covered by an
NCDC data-use agreement and is not redistributed here, so the Baijiabao rows cannot
be regenerated from a fresh clone; the archived CSV is the record of them.
