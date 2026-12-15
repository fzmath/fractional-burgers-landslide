# -*- coding: utf-8 -*-
"""One bound at a time: what each bound of the box does to the order.

Table 4 closes the upper bound on alpha; Table 5 closes every other bound of the box
of Eq. (5) one at a time, and the shares together, so that the response of the order
can be read bound by bound:

  A0        [-2, 2]     ->  [-0.5, 0.5]
  A1, A2    [0, 2]      ->  [0, 4] (loosened), [0, 1], [0, 0.5]
  A1 alone  [0, 2]      ->  [0, 0.5]   (A2 held at 2)
  A2 alone  [0, 2]      ->  [0, 0.5]   (A1 held at 2)
  lambda    [1e-6,1e6]  ->  [1e-3,1e6], [1e-6,1e3], [1e-2,1e2]

Protocol identical to box_sensitivity.py: 120-point order grid, 61-point
retardation grid, bounded linear least squares for the coefficients (BVLS when the
ordinary solution leaves the box), then `least_squares` refinement from the grid
optimum.  The linear baseline keeps its own bounds, [0, 2] on the slope, and is
computed once per record.

Output: bound_matrix.csv
"""
import json, os, time
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear, least_squares

OUT = os.environ.get("BOUNDS_OUT", os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get("CREEP_DATA_ROOT", r"G:\2026分数阶")
DATA = {
    "Gilman": os.path.join(ROOT, "Gilman", "preprocessed_data", "timeseries_clean.csv"),
    "Gradenbach": os.path.join(ROOT, "AcceleratingCreep", "processed", "timeseries_clean.csv"),
    "Achoma": os.path.join(ROOT, "Achoma", "processed", "timeseries_clean.csv"),
    "Baijiabao": os.path.join(ROOT, "白家包", "processed", "timeseries_clean.csv"),
}
A_LO = 0.05

# name, A0 bounds, A1 bounds, A2 bounds, lam bounds, alpha upper, bounds moved
CONFIGS = [
    ("box of Eq. (5)", (-2.0, 2.0), (0.0, 2.0), (0.0, 2.0), (1e-6, 1e6), 10.0, ()),
    ("A0 to [-0.5,0.5]", (-0.5, 0.5), (0.0, 2.0), (0.0, 2.0), (1e-6, 1e6), 10.0, ("A0",)),
    ("A1,A2 to 4", (-2.0, 2.0), (0.0, 4.0), (0.0, 4.0), (1e-6, 1e6), 10.0, ("A1", "A2")),
    ("A1,A2 to 1", (-2.0, 2.0), (0.0, 1.0), (0.0, 1.0), (1e-6, 1e6), 10.0, ("A1", "A2")),
    ("A1,A2 to 0.5", (-2.0, 2.0), (0.0, 0.5), (0.0, 0.5), (1e-6, 1e6), 10.0, ("A1", "A2")),
    ("A1 to 0.5", (-2.0, 2.0), (0.0, 0.5), (0.0, 2.0), (1e-6, 1e6), 10.0, ("A1",)),
    ("A2 to 0.5", (-2.0, 2.0), (0.0, 2.0), (0.0, 0.5), (1e-6, 1e6), 10.0, ("A2",)),
    ("lam >= 1e-3", (-2.0, 2.0), (0.0, 2.0), (0.0, 2.0), (1e-3, 1e6), 10.0, ("lam",)),
    ("lam <= 1e3", (-2.0, 2.0), (0.0, 2.0), (0.0, 2.0), (1e-6, 1e3), 10.0, ("lam",)),
    ("lam 1e-2..1e2", (-2.0, 2.0), (0.0, 2.0), (0.0, 2.0), (1e-2, 1e2), 10.0, ("lam",)),
]


def col_kelvin(tau, lam):
    return (1.0 - np.exp(-lam * tau)) / (1.0 - np.exp(-lam))


def B3(tau, lam, a):
    return np.column_stack([np.ones_like(tau), col_kelvin(tau, lam), tau ** a])


def solve_lin(A, y, lo, hi):
    k = A.shape[1]
    lo = np.asarray(lo, float)[:k]
    hi = np.asarray(hi, float)[:k]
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
    d = pd.read_csv(path, encoding="utf-8-sig")
    t = d["t"].values.astype(float)
    y = d["strain"].values.astype(float)
    T = t.max() - t.min()
    de = y.max() - y.min()
    tau = (t - t.min()) / T
    yy = y / de
    n = len(t)
    # linear baseline, bounds on the slope fixed at [0, 2]
    c1, r1 = solve_lin(np.column_stack([np.ones_like(tau), tau]), yy, [-2.0, 0.0], [2.0, 2.0])
    s1n = np.sqrt(r1 / (n - 2))

    for name, a0, s1, s2, lam_r, a_hi, moved in CONFIGS:
        t0 = time.time()
        lamg = np.logspace(np.log10(lam_r[0]), np.log10(lam_r[1]), 61)
        alp = np.linspace(A_LO, a_hi, 120)
        prof = np.empty_like(alp)
        plam = np.empty_like(alp)
        for i, a in enumerate(alp):
            best = min(((solve_lin(B3(tau, l, a), yy, [a0[0], s1[0], s2[0]],
                                   [a0[1], s1[1], s2[1]])[1], l) for l in lamg))
            prof[i], plam[i] = best[0], best[1]

        def res(p):
            A0, A1, A2, lam, a = p
            return B3(tau, lam, a) @ np.array([A0, A1, A2]) - yy

        i0 = int(np.argmin(prof))
        c0 = solve_lin(B3(tau, plam[i0], alp[i0]), yy, [a0[0], s1[0], s2[0]],
                       [a0[1], s1[1], s2[1]])[0]
        lo_b = np.array([a0[0], s1[0], s2[0], lam_r[0], A_LO], float)
        hi_b = np.array([a0[1], s1[1], s2[1], lam_r[1], a_hi], float)
        p0 = np.clip([*c0, plam[i0], alp[i0]], lo_b + 1e-12, hi_b - 1e-12)
        s = least_squares(res, p0, bounds=(lo_b, hi_b), xtol=1e-13, ftol=1e-13,
                          max_nfev=4000)
        x = s.x
        rss3 = float(np.sum(s.fun ** 2))
        a_hat = float(x[4])

        # which of the bounds moved in this configuration are active at the solution,
        # leaving out the ends of the box that the configuration did not move
        on = []
        if "A0" in moved and (np.isclose(x[0], a0[0], atol=1e-7) or np.isclose(x[0], a0[1], atol=1e-7)):
            on.append("A0")
        if "A1" in moved and (np.isclose(x[1], s1[0], atol=1e-7) or np.isclose(x[1], s1[1], atol=1e-7)) \
                and not (np.isclose(x[1], 0.0, atol=1e-7) or np.isclose(x[1], 2.0, atol=1e-7)):
            on.append("A1")
        if "A2" in moved and (np.isclose(x[2], s2[0], atol=1e-7) or np.isclose(x[2], s2[1], atol=1e-7)) \
                and not (np.isclose(x[2], 0.0, atol=1e-7) or np.isclose(x[2], 2.0, atol=1e-7)):
            on.append("A2")
        if "lam" in moved:
            at_moved_lo = np.isclose(x[3], lam_r[0], rtol=1e-5) and not np.isclose(lam_r[0], 1e-6)
            at_moved_hi = np.isclose(x[3], lam_r[1], rtol=1e-5) and not np.isclose(lam_r[1], 1e6)
            if at_moved_lo or at_moved_hi:
                on.append("lam")
        if "alpha" in moved and (np.isclose(x[4], a_hi, atol=1e-6) or np.isclose(x[4], A_LO, atol=1e-6)):
            on.append("alpha")

        s3n = np.sqrt(rss3 / (n - 5))
        aic = lambda k, rss, sc: 2 * k - 2 * (-0.5 * n * (np.log(2 * np.pi * sc ** 2) + 1)
                                              - rss / (2 * sc ** 2))
        rows.append(dict(site=site, config=name, n=n, alpha_hat=a_hat,
                         A0=float(x[0]), A1=float(x[1]), A2=float(x[2]),
                         lam=float(x[3]), rss3=rss3, rss1=r1,
                         dAIC=aic(5, rss3, s3n) - aic(2, r1, s1n),
                         on="+".join(on), sec=round(time.time() - t0, 1)))
        print(f"{site:11s} {name:16s} alpha={a_hat:7.4f} A0={x[0]:+.3f} "
              f"A1={x[1]:.3f} A2={x[2]:.3f} lam={x[3]:.3g} "
              f"rss3={rss3:.6f} dAIC={rows[-1]['dAIC']:+9.1f} on={rows[-1]['on']} "
              f"{rows[-1]['sec']}s", flush=True)

bm = pd.DataFrame(rows)
bm.to_csv(os.path.join(OUT, "bound_matrix.csv"), index=False, encoding="utf-8-sig")

base = bm[bm.config == "box of Eq. (5)"].set_index("site")
bm["d_alpha"] = bm.apply(lambda r: r.alpha_hat - base.alpha_hat[r.site], axis=1)
print("\n--- change in the estimated order, relative to the box of Eq. (5) ---")
print(bm.pivot_table(index="config", columns="site", values="d_alpha").round(3).to_string())
print("\n--- AIC difference against the linear model ---")
print(bm.pivot_table(index="config", columns="site", values="dAIC").round(1).to_string())
print("\n--- residual sum of squares ---")
print(bm.pivot_table(index="config", columns="site", values="rss3").round(4).to_string())
print("\n-> bound_matrix.csv")
