# -*- coding: utf-8 -*-
"""Which protocol reproduces the quoted profile intervals?

The manuscript quotes four intervals (Achoma 2.976-6.321, Baijiabao 1.137-1.388,
Gradenbach 5.819-6.572, Gilman spanning the box).  Fig. 4 is drawn in units of the
linear-model residual variance, and the width quoted for Achoma (3.34) is narrower
than that scale gives.  This script recomputes each profile with the retardation
rate refined at every order (not merely picked from a fixed 61-point grid) and
reads the 3.841 cut on both scales, so that the protocol behind the quoted numbers
can be identified instead of guessed.

Output: profile_scale_check.csv
"""
import json, os, pathlib
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

OUT = str(pathlib.Path(os.environ.get("BOUNDS_OUT", pathlib.Path(__file__).parent)))
ROOT = pathlib.Path(os.environ.get("CREEP_DATA_ROOT", r"G:\2026分数阶"))
DATA = {
    "Gilman": ROOT / "Gilman" / "preprocessed_data" / "timeseries_clean.csv",
    "Gradenbach": ROOT / "AcceleratingCreep" / "processed" / "timeseries_clean.csv",
    "Achoma": ROOT / "Achoma" / "processed" / "timeseries_clean.csv",
    "Baijiabao": ROOT / "白家包" / "processed" / "timeseries_clean.csv",
}
RANGES = {"Achoma": (0.05, 10.0), "Baijiabao": (0.6, 2.2),
          "Gilman": (0.05, 10.0), "Gradenbach": (4.5, 8.5)}


def col_kelvin(tau, lam):
    return (1.0 - np.exp(-lam * tau)) / (1.0 - np.exp(-lam))


def rss_at(tau, yy, lam, a):
    A = np.column_stack([np.ones_like(tau), col_kelvin(tau, lam), tau ** a])
    c, *_ = np.linalg.lstsq(A, yy, rcond=None)
    c = np.clip(c, [0.0, 0.0, 0.0], [2.0, 2.0, 2.0])
    d = A @ c - yy
    return float(d @ d)


rows = []
for site, path in DATA.items():
    d = pd.read_csv(str(path), encoding="utf-8-sig")
    t = d["t"].values.astype(float)
    y = d["strain"].values.astype(float)
    tau = (t - t.min()) / (t.max() - t.min())
    yy = y / (y.max() - y.min())
    f = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fits_share.json"), encoding="utf-8"))[site]
    n = f["n"]
    s1 = f["M1_rss"] / (n - 2)

    lo, hi = RANGES[site]
    al = np.linspace(lo, hi, 241)
    lamg = np.logspace(-6, 6, 61)
    prof = np.empty_like(al)
    for i, a in enumerate(al):
        # coarse grid, then a local simplex on log10(lam)
        cand = [(rss_at(tau, yy, l, a), l) for l in lamg]
        _, l0 = min(cand)
        s = least_squares(lambda p: [np.sqrt(rss_at(tau, yy, 10 ** p[0], a))],
                          [np.log10(l0)], bounds=([-7.0], [7.0]), xtol=1e-12)
        prof[i] = rss_at(tau, yy, 10 ** s.x[0], a)
    s3 = prof.min() / (n - 5)
    rec = dict(site=site, alpha_hat=float(al[prof.argmin()]), rss_min=float(prof.min()),
               s1sq=float(s1), s3sq=float(s3))
    for tag, sq in (("s1", s1), ("s3", s3)):
        dv = (prof - prof.min()) / sq
        m = dv <= 3.841
        rec[f"{tag}_lo"] = float(al[m].min())
        rec[f"{tag}_hi"] = float(al[m].max())
        rec[f"{tag}_width"] = float(al[m].max() - al[m].min())
    rows.append(rec)
    print(f"{site:11s} a={rec['alpha_hat']:6.3f}  "
          f"s1 {rec['s1_lo']:6.3f}-{rec['s1_hi']:6.3f} (w {rec['s1_width']:5.3f})  "
          f"s3 {rec['s3_lo']:6.3f}-{rec['s3_hi']:6.3f} (w {rec['s3_width']:5.3f})",
          flush=True)

pd.DataFrame(rows).to_csv(os.path.join(OUT, "profile_scale_check.csv"),
                          index=False, encoding="utf-8-sig")
