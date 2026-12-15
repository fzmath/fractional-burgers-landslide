# -*- coding: utf-8 -*-
"""Inverse-velocity (Saito 1965; Fukuzono 1985; Voight 1988) applied to the same
prefixes as the fractional extrapolation of Table 9.

The construction: estimate the rate of displacement, plot 1/v against t over the
acceleration stage, fit a straight line, and read the date where the line reaches
1/v = 0.  It contains two choices the method itself does not fix, the window over
which the rate is taken and the stretch of the rate series that is fitted; both are
swept here rather than fixed, because the point of the exercise is what the date
does when they are moved.

Sweep: window = 1, 2, 5, 10 per cent of the prefix duration, or 7, 15, 30 days
(seven settings); 1/v fitted over the last 10, 20, 30, 50 per cent of the rate
series (four settings).  Prefixes: 70, 80, 90 per cent of the epochs, as in
prefix_date_all.py, so that the error is the predicted day minus the day the full
record ends, comparable with err_est in prefix_dates_all.csv.

Rate points at which v <= 0 are dropped: 1/v is undefined there.

Outputs
  inverse_velocity_configs.csv   one row per prefix x window x tail
  inverse_velocity_summary.csv   per prefix: how many settings date the failure,
                                 and the range of those dates
  record_rate_deciles.csv        mean rate by decile of each record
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
WINDOWS = [("f01", 0.01), ("f02", 0.02), ("f05", 0.05), ("f10", 0.10),
           ("d07", 7.0), ("d15", 15.0), ("d30", 30.0)]
TAILS = [10, 20, 30, 50]
HORIZON = 100.0          # horizon in record lengths, as in prefix_date_all.py


def rate(t, e, w):
    """Centred rate over a time window w: (t_mid, v)."""
    tm, vm = [], []
    for i in range(len(t)):
        if t[i] - w / 2.0 < t[0] or t[i] + w / 2.0 > t[-1]:
            continue
        lo = np.searchsorted(t, t[i] - w / 2.0)
        hi = np.searchsorted(t, t[i] + w / 2.0) - 1
        if hi <= lo:
            continue
        dt = t[hi] - t[lo]
        if dt <= 0:
            continue
        tm.append(0.5 * (t[lo] + t[hi]))
        vm.append((e[hi] - e[lo]) / dt)
    return np.array(tm), np.array(vm)


rows, deciles = [], []
for site, path in DATA.items():
    d = pd.read_csv(path, encoding="utf-8-sig")
    t_all = d["t"].values.astype(float)
    e_all = d["strain"].values.astype(float)
    t_end = float(t_all.max())

    # record shape: mean rate by decile of the full record
    edges = np.linspace(t_all[0], t_end, 11)
    for i in range(10):
        sel = (t_all >= edges[i]) & (t_all <= edges[i + 1])
        if sel.sum() < 2 or edges[i + 1] <= edges[i]:
            continue
        tt, ee = t_all[sel], e_all[sel]
        deciles.append(dict(site=site, decile=i + 1, t_from=float(tt[0]),
                            t_to=float(tt[-1]), n=int(sel.sum()),
                            rise=float(ee[-1] - ee[0]),
                            rate=float((ee[-1] - ee[0]) / (tt[-1] - tt[0]))))

    for frac in FRACS:
        k = int(round(frac * len(t_all)))
        t, e = t_all[:k], e_all[:k]
        dur = float(t[-1] - t[0])
        for tag, wv in WINDOWS:
            w = wv * dur if tag.startswith("f") else wv
            tm, vm = rate(t, e, w)
            n_drop = int((vm <= 0).sum())
            tm, vm = tm[vm > 0], vm[vm > 0]
            for tw in TAILS:
                if len(tm) < 6:
                    continue
                cut = tm[-1] - tw / 100.0 * (tm[-1] - tm[0])
                sel = tm >= cut
                if sel.sum() < 4 or np.ptp(1.0 / vm[sel]) <= 0:
                    continue
                b1, b0 = np.polyfit(tm[sel], 1.0 / vm[sel], 1)
                tf = -b0 / b1 if b1 < 0 else np.nan
                if np.isfinite(tf) and tf > t[0] + HORIZON * dur:
                    tf = np.nan
                rows.append(dict(site=site, frac=frac, n=k, win=tag,
                                 win_days=round(w, 1), tail=tw, n_rate=int(sel.sum()),
                                 n_drop=n_drop, slope=b1, tf=tf,
                                 err=(tf - t_end) if np.isfinite(tf) else np.nan,
                                 true_remain=t_end - float(t[-1])))

cfg = pd.DataFrame(rows)
cfg.to_csv(os.path.join(OUT, "inverse_velocity_configs.csv"), index=False,
           encoding="utf-8-sig")
pd.DataFrame(deciles).to_csv(os.path.join(OUT, "record_rate_deciles.csv"),
                             index=False, encoding="utf-8-sig")

summ = []
for (site, frac), g in cfg.groupby(["site", "frac"]):
    c = g.dropna(subset=["err"])
    summ.append(dict(site=site, frac=frac, remain=float(g.true_remain.iloc[0]),
                     n_cfg=len(g), n_cross=len(c),
                     lo=float(c.err.min()) if len(c) else np.nan,
                     med=float(c.err.median()) if len(c) else np.nan,
                     hi=float(c.err.max()) if len(c) else np.nan,
                     n_early=int((c.err < 0).sum()) if len(c) else 0))
s = pd.DataFrame(summ)
s.to_csv(os.path.join(OUT, "inverse_velocity_summary.csv"), index=False,
         encoding="utf-8-sig")

fr_path = os.environ.get("FORECAST_PREFIX_DATES",
                        os.path.join(OUT, "prefix_dates_all.csv"))
fr = pd.read_csv(fr_path, encoding="utf-8-sig")
cmp = s.merge(fr[["site", "frac", "err_est"]], on=["site", "frac"])
print("--- inverse velocity against the fractional extrapolation (days) ---")
print(cmp[["site", "frac", "remain", "err_est", "n_cfg", "n_cross",
           "lo", "med", "hi", "n_early"]].round(1).to_string(index=False))

ach = cmp[cmp.site == "Achoma"]
cen = cmp[cmp.site != "Achoma"]
print(f"\nall settings: {len(cfg)}, of which {int(cfg.err.notna().sum())} date the end"
      f"  ({100*cfg.err.notna().mean():.0f} per cent)")
print(f"Achoma: {int(ach.n_cross.sum())} of {int(ach.n_cfg.sum())}; errors "
      f"{ach.lo.min():.1f} to {ach.hi.max():.1f} d on windows of "
      f"{ach.remain.min():.0f}-{ach.remain.max():.0f} d; median by prefix "
      + ", ".join(f"{v:+.1f}" for v in ach.med))
print(f"censored records: {int(cen.n_cross.sum())} of {int(cen.n_cfg.sum())} dations; "
      f"errors {cen.lo.min():.0f} to {cen.hi.max():.0f} d; median by prefix "
      + ", ".join(f"{v:+.0f}" for v in cen.groupby('site').med.first()))
print("\n--- mean rate by decile (fastest decile in brackets) ---")
dd = pd.DataFrame(deciles)
for site, g in dd.groupby("site"):
    fastest = g.loc[g.rate.idxmax()]
    print(f"  {site}: last decile {g.rate.iloc[-1]:+.2e}, fastest decile "
          f"{int(fastest.decile)} ({fastest.rate:+.2e})  "
          f"[{', '.join(f'{r:+.0e}' for r in g.rate)}]")
print("\n--- rate points dropped, v <= 0 ---")
print(cfg.groupby(["site"]).n_drop.max().to_string())
