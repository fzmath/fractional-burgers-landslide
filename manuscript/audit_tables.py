# -*- coding: utf-8 -*-
"""One consistent audit table set for the MgS manuscript.

Everything is computed from the converged fits in the dimensionless share
parameterisation (fits_share.json), so Table 2, Table 3 and Table 4 in the
manuscript all refer to the same set of estimates.

Table 2  fits, R2, order, info criteria at full sample
Table 3  Delta AIC under four likelihood/sampling conventions
Table 4  Delta AIC after thinning the record to the first ACF crossing
"""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
_DATA = os.environ.get("CREEP_DATA_ROOT", os.path.join(HERE, "..", "data"))
TAB = os.environ.get("MGS_TABLES", os.path.join(HERE, "tables"))
import json

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

OUT = TAB
os.makedirs(OUT, exist_ok=True)
FITS = os.path.join(OUT, "fits_share.json")
DATA = {
    "Gilman":     os.path.join(_DATA, "Gilman", "timeseries_clean.csv"),
    "Gradenbach": os.path.join(_DATA, "Gradenbach", "timeseries_clean.csv"),
    "Achoma":     os.path.join(_DATA, "Achoma", "timeseries_clean.csv"),
    "Baijiabao":  os.path.join(_DATA, "Baijiabao", "timeseries_clean.csv"),
}
A_LO = np.array([-2.0, 0.0, 0.0])
A_HI = np.array([2.0, 2.0, 2.0])


def kelvin(tau, lam):
    return (1.0 - np.exp(-lam * tau)) / (1.0 - np.exp(-lam))


def pred3(p, tau):
    A0, A1, A2, lam, a = p
    return A0 + A1 * kelvin(tau, lam) + A2 * tau ** a


def pred2(p, tau, lam):
    A0, A1, A3 = p[:3]
    return A0 + A1 * kelvin(tau, lam) + A3 * tau


def pred1(p, tau):
    return p[0] + p[1] * tau


def solve_lin(B, y):
    c, *_ = np.linalg.lstsq(B, y, rcond=None)
    if np.any(c < A_LO[: B.shape[1]]) or np.any(c > A_HI[: B.shape[1]]):
        from scipy.optimize import lsq_linear
        c = lsq_linear(B, y, bounds=(A_LO[: B.shape[1]], A_HI[: B.shape[1]])).x
    return c, float(np.sum((B @ c - y) ** 2))


def B2(tau, lam):
    return np.column_stack([np.ones_like(tau), kelvin(tau, lam), tau])


def fit2(tau, y):
    LAM = np.logspace(-6, 6, 160)
    best = None
    for lam in LAM:
        c, rss = solve_lin(B2(tau, lam), y)
        if best is None or rss < best[1]:
            best = (np.array([*c, lam]), rss)
    return best[0], float(best[1])


def acf(x, lag):
    x = x - x.mean()
    return float(np.dot(x[:-lag], x[lag:]) / np.dot(x, x))


def aic(rss, n, k, s2):
    return n * np.log(2 * np.pi * s2) + rss / s2 + 2 * k


def fit3(tau, y, start):
    def res(p):
        return pred3(p, tau) - y
    lo = np.array([-2, 0, 0, 1e-6, 0.05])
    hi = np.array([2, 2, 2, 1e6, 10.0])
    best = None
    starts = [np.clip(start, lo + 1e-9, hi - 1e-9)]
    # a few deterministic restarts around the full-sample optimum
    rng = np.random.default_rng(7)
    for _ in range(6):
        s = np.array([rng.uniform(-0.2, 0.2), rng.uniform(0.05, 0.9),
                      rng.uniform(0.05, 0.9), 10 ** rng.uniform(-6, 1),
                      rng.uniform(0.2, 6)])
        starts.append(np.clip(s, lo + 1e-9, hi - 1e-9))
    for s in starts:
        r = least_squares(res, s, bounds=(lo, hi), x_scale=[1, 1, 1, 1, 1], max_nfev=4000)
        if best is None or r.cost < best.cost:
            best = r
    return best.x, float(2 * best.cost)


def main():
    fits = json.load(open(FITS, encoding="utf-8"))
    rows2, rows3, rows4 = [], [], []

    for site, path in DATA.items():
        d = pd.read_csv(path)
        t = d.iloc[:, 0].to_numpy(float)
        y = d.iloc[:, 1].to_numpy(float)
        o = np.argsort(t)
        t, y = t[o], y[o]
        st = fits[site]
        T, de = st["T"], st["de"]
        tau = (t - t[0]) / T
        yy = y / de
        n = len(t)
        tss = float(np.sum((yy - yy.mean()) ** 2))
        sA2 = float(np.var(np.diff(y) / de, ddof=1) / 2.0)

        p1 = np.array(st["M1_p"])
        p3 = np.array(st["M3_p"])
        p2, rss2 = fit2(tau, yy)
        lam2 = p2[3]

        r1 = yy - pred1(p1, tau)
        r2 = yy - pred2(p2, tau, lam2)
        r3 = yy - pred3(p3, tau)
        rss = {"M1": float(np.sum(r1 ** 2)), "M2": rss2,
               "M3": float(np.sum(r3 ** 2))}
        pp = {"M1": p1, "M2": p2, "M3": p3}
        kk = {"M1": 2, "M2": 4, "M3": 5}
        rr = {"M1": r1, "M2": r2, "M3": r3}
        rho = {m: acf(rr[m], 1) for m in rr}
        neff = {m: n * (1 - rho[m]) / (1 + rho[m]) if rho[m] < 0.9999 else 1.0 for m in rr}
        s2 = {m: rss[m] / n for m in rss}

        rows2.append(dict(site=site, n=n, T=T, de=de,
                          alpha=float(p3[4]), lam=float(p3[3]),
                          A0=float(p3[0]), A1=float(p3[1]), A2=float(p3[2]),
                          r2_M1=1 - rss["M1"] / tss, r2_M2=1 - rss["M2"] / tss,
                          r2_M3=1 - rss["M3"] / tss,
                          rho_M1=rho["M1"], rho_M3=rho["M3"],
                          neff_M1=neff["M1"], neff_M3=neff["M3"],
                          acf1_M3=acf(r3, 1), acf10_M3=acf(r3, 10)))

        for conv, fn in [("A_fixed_noise", lambda m: aic(rss[m], n, kk[m], sA2)),
                         ("B_sigma_hat", lambda m: aic(rss[m], n, kk[m], s2[m])),
                         ("C_neff_model", lambda m: aic(rss[m], neff[m], kk[m], s2[m])),
                         ("D_neff_common", lambda m: aic(rss[m], neff["M3"], kk[m], s2[m]))]:
            a = {m: fn(m) for m in rss}
            rows3.append(dict(site=site, conv=conv, aic_M1=a["M1"], aic_M2=a["M2"],
                              aic_M3=a["M3"], dAIC_M2=a["M2"] - a["M1"],
                              dAIC_M3=a["M3"] - a["M1"], sA2=sA2,
                              sigma_hat_M3=np.sqrt(s2["M3"])))

        # ---- decorrelation: thin to first ACF crossing below threshold ----
        for thr in (0.5, 0.3):
            L = 1
            while L < n // 2 and acf(r3, L) > thr:
                L += 1
            idx = np.arange(0, n, L)
            ts, ys = tau[idx], yy[idx]
            c1, rss1 = solve_lin(np.column_stack([np.ones_like(ts), ts]), ys)
            p3s, rss3 = fit3(ts, ys, p3)
            ns = len(ts)
            # AIC on thinned data: independent residuals assumed
            s1, s3 = rss1 / ns, rss3 / ns
            a1 = aic(rss1, ns, 2, s1)
            a3 = aic(rss3, ns, 5, s3)
            rows4.append(dict(site=site, thr=thr, L=int(L), n_sub=ns,
                              rss_M1=rss1, rss_M3=rss3,
                              dAIC_M3=a3 - a1, best="M3" if a3 < a1 else "M1",
                              alpha_thin=float(p3s[4]), lam_thin=float(p3s[3]),
                              r2_M1=1 - rss1 / float(np.sum((ys - ys.mean()) ** 2)),
                              r2_M3=1 - rss3 / float(np.sum((ys - ys.mean()) ** 2))))

    d2 = pd.DataFrame(rows2)
    d3 = pd.DataFrame(rows3)
    d4 = pd.DataFrame(rows4)
    d2.to_csv(os.path.join(OUT, "mgs_table2_fits.csv"), index=False, encoding="utf-8-sig")
    d3.to_csv(os.path.join(OUT, "mgs_table3_aic_conventions.csv"), index=False, encoding="utf-8-sig")
    d4.to_csv(os.path.join(OUT, "mgs_table4_decorrelated.csv"), index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 240)
    print(d2.round(4).to_string(index=False))
    print()
    print(d3.pivot(index="site", columns="conv", values="dAIC_M3").round(2).to_string())
    print()
    print(d4.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
