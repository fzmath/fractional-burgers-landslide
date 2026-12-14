# -*- coding: utf-8 -*-
"""Linear-extrapolation baseline for the prefix date test (Sect. 5.5).

Same prefixes (70 / 80 / 90 per cent), same target (the strain recorded at the end
of the full record), same search horizon as `prefix_date_all.py`.  The baseline is
what a monitoring report would do without a creep law: take the rate over the last
part of the series and run it straight to the target.  The window is the last tenth
of the prefix epochs (at least five points); 5 and 20 per cent are also computed, to
show how far the answer moves with that choice.

Output: prefix_linear.csv
"""
import os
import numpy as np
import pandas as pd

_ROOT = os.environ.get("CREEP_DATA_ROOT", r"G:\2026分数阶")
OUT = os.environ.get("FORECAST_OUT", os.path.dirname(os.path.abspath(__file__)))
DATA = {
    "Gilman": os.path.join(_ROOT, "Gilman", "preprocessed_data", "timeseries_clean.csv"),
    "Gradenbach": os.path.join(_ROOT, "AcceleratingCreep", "processed", "timeseries_clean.csv"),
    "Achoma": os.path.join(_ROOT, "Achoma", "processed", "timeseries_clean.csv"),
    "Baijiabao": os.path.join(_ROOT, "白家包", "processed", "timeseries_clean.csv"),
}
FRACS = [0.70, 0.80, 0.90]
WINS = [0.05, 0.10, 0.20]

rows = []
for site, path in DATA.items():
    d = pd.read_csv(path, encoding="utf-8-sig")
    t_all = d["t"].values.astype(float)
    e_all = d["strain"].values.astype(float)
    t_end, e_tar = float(t_all.max()), float(e_all[-1])
    print(f"\n=== {site}: {len(t_all)} pts, end {t_end:.1f} d", flush=True)

    for frac in FRACS:
        k = int(round(frac * len(t_all)))
        t, e = t_all[:k], e_all[:k]
        remain = t_end - t.max()
        horizon = t.min() + 100.0 * (t.max() - t.min())
        row = dict(site=site, frac=frac, n=k, t_prefix_end=float(t.max()),
                   true_remain=remain)
        for w in WINS:
            m = max(5, int(round(w * k)))
            ts, es = t[-m:], e[-m:]
            b1, b0 = np.polyfit(ts, es, 1)
            tag = f"w{int(w*100):02d}"
            if b1 <= 0:
                pred, flag = np.nan, "no-cross"
            elif b0 + b1 * t.max() >= e_tar:
                pred, flag = float(t.max()), "in-prefix"
            else:
                pred = (e_tar - b0) / b1
                flag = "ok" if pred <= horizon else "beyond-horizon"
            row[f"m_{tag}"] = m
            row[f"pred_{tag}"] = pred
            row[f"err_{tag}"] = np.nan if not np.isfinite(pred) else pred - t_end
            row[f"flag_{tag}"] = flag
        rows.append(row)
        print(f"  f={frac:.2f} n={k:5d} remain={remain:7.1f} | "
              f"5%: {row['err_w05']:+8.1f} | 10%: {row['err_w10']:+8.1f} | "
              f"20%: {row['err_w20']:+8.1f}  [{row['flag_w10']}]", flush=True)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "prefix_linear.csv"), index=False, encoding="utf-8-sig")

fr = pd.read_csv(os.path.join(OUT, "prefix_dates_all.csv"), encoding="utf-8-sig")
mrg = df.merge(fr[["site", "frac", "alpha_est", "err_est"]], on=["site", "frac"])
mrg["pct_frac"] = (mrg["err_est"].abs() / mrg["true_remain"] * 100).round()
mrg["pct_lin"] = (mrg["err_w10"].abs() / mrg["true_remain"] * 100).round()
print("\n--- fractional (order from the prefix) vs linear at the last tenth ---")
print(mrg[["site", "frac", "true_remain", "alpha_est", "err_est", "pct_frac",
           "err_w10", "pct_lin"]].round(2).to_string(index=False))
print("\nmean |err|: fractional %.1f d, linear %.1f d"
      % (mrg["err_est"].abs().mean(), mrg["err_w10"].abs().mean()))
print("-> prefix_linear.csv")
