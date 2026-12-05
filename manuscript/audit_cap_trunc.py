# -*- coding: utf-8 -*-
"""Order-cap and truncation diagnostics in the same dimensionless box.

The estimator is seeded by a rough (order, rate) grid so that each truncated
record is fitted from a near-global starting point, then refined by bounded
least squares.  This keeps the cells comparable with Table 2 of the
manuscript and avoids start-dependent basins.
"""
import json
import os
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from audit_tables import DATA, FITS, pred3, kelvin, solve_lin

OUT = os.path.dirname(FITS)
LO_A = np.array([-2, 0, 0, 1e-6, 0.05], float)
A_GRID = np.array([0.3, 0.6, 1.0, 1.3, 1.8, 2.5, 3.5, 5.0, 7.0, 9.5])
LAM_GRID = 10.0 ** np.arange(-6, 3, 0.5)


def B3(tau, lam, a):
    return np.column_stack([np.ones_like(tau), kelvin(tau, lam), tau ** a])


def seed(tau, y):
    best = None
    for a in A_GRID:
        for lam in LAM_GRID:
            c, rss = solve_lin(B3(tau, lam, a), y)
            if best is None or rss < best[1]:
                best = (np.array([*c, lam, a]), rss)
    return best


def fit3(tau, y, cap=10.0):
    hi = np.array([2, 2, 2, 1e6, cap], float)
    p0, _ = seed(tau, y)
    p0 = np.clip(p0, LO_A + 1e-12, hi - 1e-12)

    def res(p):
        return pred3(p, tau) - y

    best = None
    for s in (p0, np.clip(p0 * np.array([1, 1, 1, 1, 0.6]), LO_A + 1e-12, hi - 1e-12)):
        r = least_squares(res, s, bounds=(LO_A, hi), max_nfev=3000)
        if best is None or r.cost < best.cost:
            best = r
    return best.x, float(2 * best.cost)


def main():
    fits = json.load(open(FITS, encoding="utf-8"))
    cap_rows, trunc_rows = [], []

    for site, path in DATA.items():
        d = pd.read_csv(path)
        t0 = d.iloc[:, 0].to_numpy(float)
        y0 = d.iloc[:, 1].to_numpy(float)
        o = np.argsort(t0)
        t, y = t0[o], y0[o]
        st = fits[site]
        T, de = st["T"], st["de"]
        tau = (t - t[0]) / T
        yy = y / de

        for cap in (2.0, 3.0, 5.0, 10.0):
            p, rss = fit3(tau, yy, cap=cap)
            cap_rows.append(dict(site=site, alpha_cap=cap, alpha_hat=float(p[4]),
                                 rss=rss, at_cap=bool(abs(p[4] - cap) < 2e-3)))
            print(f"{site:11s} cap={cap:5.1f}  alpha={p[4]:7.3f}  rss={rss:.5f}")

    pd.DataFrame(cap_rows).to_csv(os.path.join(OUT, "mgs_table4_alpha_cap.csv"),
                                  index=False, encoding="utf-8-sig")

    site = "Gradenbach"
    d = pd.read_csv(DATA[site])
    t0 = d.iloc[:, 0].to_numpy(float)
    y0 = d.iloc[:, 1].to_numpy(float)
    o = np.argsort(t0)
    t, y = t0[o], y0[o]
    st = fits[site]
    T, de = st["T"], st["de"]
    n = len(t)
    for frac in (1.00, 0.97, 0.95, 0.90, 0.80, 0.70):
        m = int(round(n * frac))
        tt = t[:m]
        tau = (tt - t[0]) / T
        p, rss = fit3(tau, y[:m] / de, cap=10.0)
        trunc_rows.append(dict(site=site, kept=frac, n=m, alpha_hat=float(p[4]),
                               lam=float(p[3]), rss=rss,
                               at_cap=bool(abs(p[4] - 10.0) < 2e-3)))
        print(f"kept={frac:4.2f} n={m:5d} alpha={p[4]:7.3f} at_cap={abs(p[4]-10)<2e-3}")

    pd.DataFrame(trunc_rows).to_csv(os.path.join(OUT, "mgs_table5_truncation.csv"),
                                    index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
