# -*- coding: utf-8 -*-
"""Bound sensitivity beyond the order (Sect. 5.3 follow-up).

Table 4 moves the upper bound on alpha only, with every other bound of the box held
fixed.  A reader can ask whether the other four bounds matter as much.  This script
moves them in turn, leaving the alpha bound at [0.05, 10]:

  shares   the admissible range of A1, A2 (and A0 on the low side): [0, 2] as in the
           paper, then [0, 0.5], [0, 1] and [0, 4]
  lam      the retardation range: 1e-6 .. 1e6 as in the paper, then 1e-3 .. 1e3 and
           1e-2 .. 1e2

For each configuration the order is estimated on the same grid-and-refine protocol as
unified_bounds_share.py, and the residual-scale AIC difference against the linear
model is recorded.

Output: box_sensitivity.csv.  The profile cut itself is drawn by replot_profile.py, in
units of the residual variance of the fractional model.
"""
import json, os, pathlib, time
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear, least_squares

OUT = str(pathlib.Path(os.environ.get("BOUNDS_OUT", pathlib.Path(__file__).parent)))
ROOT = pathlib.Path(os.environ.get("CREEP_DATA_ROOT", r"G:\2026分数阶"))
DATA = {
    "Gilman": ROOT / "Gilman" / "preprocessed_data" / "timeseries_clean.csv",
    "Gradenbach": ROOT / "AcceleratingCreep" / "processed" / "timeseries_clean.csv",
    "Achoma": ROOT / "Achoma" / "processed" / "timeseries_clean.csv",
    "Baijiabao": ROOT / "白家包" / "processed" / "timeseries_clean.csv",
}
A_LO, A_HI = 0.05, 10.0
ALP_G = np.linspace(A_LO, A_HI, 120)

CONFIGS = [
    ("base",          dict(a0=(-2.0, 2.0), share=(0.0, 2.0), lam=(1e-6, 1e6))),
    ("share<=0.5",    dict(a0=(-2.0, 2.0), share=(0.0, 0.5), lam=(1e-6, 1e6))),
    ("share<=1",      dict(a0=(-2.0, 2.0), share=(0.0, 1.0), lam=(1e-6, 1e6))),
    ("share<=4",      dict(a0=(-2.0, 2.0), share=(0.0, 4.0), lam=(1e-6, 1e6))),
    ("lam 1e-3..1e3", dict(a0=(-2.0, 2.0), share=(0.0, 2.0), lam=(1e-3, 1e3))),
    ("lam 1e-2..1e2", dict(a0=(-2.0, 2.0), share=(0.0, 2.0), lam=(1e-2, 1e2))),
]


def col_kelvin(tau, lam):
    return (1.0 - np.exp(-lam * tau)) / (1.0 - np.exp(-lam))


def B3(tau, lam, a):
    return np.column_stack([np.ones_like(tau), col_kelvin(tau, lam), tau ** a])


def solve_lin(A, y, a0, share):
    k = A.shape[1]
    lo = np.array([a0[0], share[0], share[0]], float)[:k]
    hi = np.array([a0[1], share[1], share[1]], float)[:k]
    try:
        c = np.linalg.solve(A.T @ A, A.T @ y)
        if np.all(c >= lo) and np.all(c <= hi):
            d = A @ c - y
            return c, float(d @ d)
    except np.linalg.LinAlgError:
        pass
    r = lsq_linear(A, y, bounds=(lo, hi), method="bvls", lsq_solver="exact", tol=1e-12)
    return r.x, float(r.cost * 2.0)


rows = []
for site, path in DATA.items():
    d = pd.read_csv(str(path), encoding="utf-8-sig")
    t = d["t"].values.astype(float)
    y = d["strain"].values.astype(float)
    T = t.max() - t.min()
    de = y.max() - y.min()
    tau = (t - t.min()) / T
    yy = y / de
    n = len(t)

    for name, cfg in CONFIGS:
        t0 = time.time()
        lamg = np.logspace(np.log10(cfg["lam"][0]), np.log10(cfg["lam"][1]), 61)
        prof = np.empty_like(ALP_G)
        plam = np.empty_like(ALP_G)
        for i, a in enumerate(ALP_G):
            best = min(((solve_lin(B3(tau, l, a), yy, cfg["a0"], cfg["share"])[1], l)
                        for l in lamg))
            prof[i], plam[i] = best[0], best[1]

        c1, r1 = solve_lin(np.column_stack([np.ones_like(tau), tau]), yy,
                           cfg["a0"], cfg["share"])

        def res(p):
            A0, A1, A2, lam, a = p
            return B3(tau, lam, a) @ np.array([A0, A1, A2]) - yy

        i0 = int(np.argmin(prof))
        c0 = solve_lin(B3(tau, plam[i0], ALP_G[i0]), yy, cfg["a0"], cfg["share"])[0]
        lo_b = np.array([cfg["a0"][0], cfg["share"][0], cfg["share"][0],
                         cfg["lam"][0], A_LO], float)
        hi_b = np.array([cfg["a0"][1], cfg["share"][1], cfg["share"][1],
                         cfg["lam"][1], A_HI], float)
        p0 = np.clip([*c0, plam[i0], ALP_G[i0]], lo_b + 1e-12, hi_b - 1e-12)
        s = least_squares(res, p0, bounds=(lo_b, hi_b), xtol=1e-13, ftol=1e-13,
                          max_nfev=4000)
        rss3 = float(np.sum(s.fun ** 2))
        a_hat = float(s.x[4])
        At = (a_hat <= A_LO + 1e-6) or (a_hat >= A_HI - 1e-6)
        lo_check = np.array([cfg["a0"][0], cfg["share"][0], cfg["share"][0]])
        hi_check = np.array([cfg["a0"][1], cfg["share"][1], cfg["share"][1]])
        on_share = bool(np.any(np.isclose(s.x[:3], lo_check, atol=1e-8))
                        or np.any(np.isclose(s.x[:3], hi_check, atol=1e-8)))

        s1 = np.sqrt(r1 / (n - 2))
        s3 = np.sqrt(rss3 / (n - 5))
        aic = lambda k, rss, sc: 2 * k - 2 * (-0.5 * n * (np.log(2 * np.pi * sc ** 2) + 1)
                                              - rss / (2 * sc ** 2))
        rows.append(dict(site=site, config=name, n=n, alpha_hat=a_hat,
                         alpha_at_bound=At, A=[round(float(v), 3) for v in s.x[:3]],
                         lam=float(s.x[3]), rss3=rss3, rss1=r1,
                         dAIC=aic(5, rss3, s3) - aic(2, r1, s1),
                         share_on_bound=on_share, sec=round(time.time() - t0, 1)))
        print(f"{site:11s} {name:14s} alpha={a_hat:7.4f} A={rows[-1]['A']} "
              f"lam={s.x[3]:.3g} rss={rss3:.4f} dAIC={rows[-1]['dAIC']:+9.1f} "
              f"share_bound={on_share} {rows[-1]['sec']}s", flush=True)

bs = pd.DataFrame(rows)
bs.to_csv(os.path.join(OUT, "box_sensitivity.csv"), index=False, encoding="utf-8-sig")
