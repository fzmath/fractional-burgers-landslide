# `experiment_d/bounds` — the admissible box behind Section 4.3

The order is estimated under a bounded box. Table 4 moves the upper bound on the
order, Table 5 moves the other four bounds, and Fig. 4 plots the profile of the
residual sum of squares over the order with the box drawn on the same axis. This
folder holds the scripts and the archived output for those three items.

| File | Content |
|---|---|
| `box_sensitivity.py` | Table 5: order re-estimated with the shares and the retardation range moved in turn, alpha bound held at 10 |
| `box_sensitivity.csv` | Table 5 as computed: `alpha_hat`, the three coefficients, `lam`, `rss`, `dAIC`, and whether a coefficient sat on an edge |
| `replot_profile.py` | Fig. 4: four profiles from `alpha_profile_share.csv`, cut at 3.841 in units of the residual variance of the fractional model |
| `alpha_profile_share.csv` | the profile behind Fig. 4: `site`, `alpha`, `rss`, `lam` on a 120-point order grid and a 61-point rate grid |
| `mgs_table4_alpha_cap.csv` | Table 4: the same records under alpha bounds 2, 3, 5 and 10 |

## Table 5 protocol

Same grid-and-refine inversion as the rest of the audit, with the bound on the
order left at 10 and one group of bounds changed per run: the shares of the three
coefficients at 1, 2 (the published box) and 4 times the recorded rise, the
retardation range at $10^{-6}$–$10^{6}$ (the published box), $10^{-3}$–$10^{3}$
and $10^{-2}$–$10^{2}$, and finally the shares capped at half the recorded rise.

The last of these is the only change that moves an estimate by more than a
hundredth, and the residual sum of squares rises with it: 0.6632 to 0.6633 on
Gilman, 5.688 to 5.823 on Gradenbach, 0.0701 to 0.0737 on Achoma and 7.121 to
8.142 on Baijiabao. Because the cap mis-specifies both models, the criterion moves
with it as well.

## Reproducing

```bash
# from the repository root
python experiment_d/bounds/box_sensitivity.py     # Table 5, about 6 minutes
python experiment_d/bounds/replot_profile.py      # Fig. 4, seconds
```

Records are read from `$env:CREEP_DATA_ROOT/<Record>/timeseries_clean.csv` when
that variable is set, and from `G:/2026分数阶/<Record>/...` otherwise. Output goes
beside the script, or to `$env:BOUNDS_OUT` if set. The **Baijiabao** series is
covered by an NCDC data-use agreement and is not redistributed here, so the
Baijiabao rows cannot be regenerated from a fresh clone; the archived CSV is the
record of them.
