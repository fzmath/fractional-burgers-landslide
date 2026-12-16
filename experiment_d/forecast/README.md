# Time to a further rise (Sect. 5.3, Tables 7-9, Figs. 5-6)

The fits of `../fits_share.json` are continued past the last observation and the
time is recorded at which the normalised rise grows by a further fraction
`delta` of the rise already recorded. At every order the retardation rate and the
three compliance shares are re-fitted, so the order is the only thing held.

| file | what it produces |
| --- | --- |
| `forecast_leadtime.py` | `forecast_leadtime.csv`: lead time to `delta` = 0.10 / 0.25 / 0.50 for the four records at stated orders (2, 3, 5, 10, and the fitted or interval-end orders), with the profile chi-square difference. Table 7. |
| `forecast_achoma_prefix.py` | `forecast_achoma_prefix.csv`: Achoma fitted on 70 / 80 / 90 per cent prefixes, forecast to the displacement observed at failure, order free or fixed at 2.976 / 4.456 / 5.000 / 6.321. Table 8. |
| `prefix_date_all.py` | `prefix_dates_all.csv`: the same prefix test on all four records, at 70 / 80 / 90 per cent, order free or held at the complete-record value; the target is the displacement recorded at the end of each series. Table 9. |
| `prefix_linear_baseline.py` | `prefix_linear.csv`: the same test with a straight line through the last 5 / 10 / 20 per cent of each prefix instead of the creep law, run to the same displacement. Quoted in Sect. 5.5. |
| `inverse_velocity.py` | `inverse_velocity_configs.csv`, `inverse_velocity_summary.csv`, `record_rate_deciles.csv`: the Saito--Fukuzono--Voight construction on the same prefixes, the rate taken over seven windows and 1/v fitted over four tails. 121 of the 252 settings date the end of the record; on Achoma the dates run from 26 days early to 82 days late, and the fastest tenth of the record is never the last. Quoted in Sect. 5.3. |
| `fig_forecast_cap.py` | `forecast_gradenbach_dense.csv` (cached scan over order 2.0-8.0 in steps of 0.2) and the two panels of Fig. 5. |
| `fig_transfer.py` | `fig_transfer.pdf` / `.png`, Fig. 6: the chain from a bound to a date. Panel (a) fitted order against the bound on it for the four records, from `../bounds/mgs_table4_alpha_cap.csv`; panel (b) the date against the same bound at Gradenbach, read from `forecast_gradenbach_dense.csv`, with the dates spanned by the 95 per cent profile interval shaded and the 421 d spread between the 1545 d at bound 2 and the 1124 d at the fitted 6.169 marked. |
| `verify_forecast.py` | independent checks: every extrapolated crossing reproduces `y(1) + delta` to 1e-10, every Achoma forecast hits the observed failure displacement, and the fitted order is re-obtained from five-parameter `least_squares` at 40 random starts. |

Records are the cleaned series of `../../data` (see the top-level README); the
scripts read them from the local audit directory and write their tables beside
themselves. `delta` and the ten-record-length search horizon are the only free
settings, and both are stated in the caption of Table 7.
