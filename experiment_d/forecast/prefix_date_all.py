# -*- coding: utf-8 -*-
"""Prefix date test on all four records (same machinery as forecast_achoma_prefix.py).

For each record: fit M3 to the first 70/80/90 per cent of the epochs, then ask on
what day the prefix-fitted curve reaches the strain actually observed at the end of
the full record.  The error is that predicted day minus the true end day.  Two
variants: order estimated from the prefix, and order held at the full-record value.
Records are normalised on their own prefix (as in the Achoma table), so the fitted
order is the one a forecaster would have had at that time.

Output: prefix_dates_all.csv
"""
import json, os
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear, minimize_scalar

_ROOT = os.environ.get("CREEP_DATA_ROOT", r"G:\2026分数阶")
_OUT = os.environ.get("FORECAST_OUT", os.path.dirname(os.path.abspath(__file__)))
OUT = _OUT
DATA = {
    "Gilman": os.path.join(_ROOT, "Gilman", "preprocessed_data", "timeseries_clean.csv"),
    "Gradenbach": os.path.join(_ROOT, "AcceleratingCreep", "processed", "timeseries_clean.csv"),
    "Achoma": os.path.join(_ROOT, "Achoma", "processed", "timeseries_clean.csv"),
    "Baijiabao": os.path.join(_ROOT, "白家包", "processed", "timeseries_clean.csv"),
}
A0_LO, COEF_HI = -2.0, 2.0
LAM_LO, LAM_HI = 1e-6, 1e6
A_LO, A_HI = 0.05, 10.0
FRACS = [0.70, 0.80, 0.90]

fits_path = next(p for p in (os.environ.get("FORECAST_FITS"),
                             os.path.join(OUT, "fits_share.json"),
                             os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                          "..", "fits_share.json"))
                 if p and os.path.exists(p))
fits = json.load(open(fits_path, encoding="utf-8"))


def col_kelvin(tau, lam):
    return (1.0 - np.exp(-lam * tau)) / (1.0 - np.exp(-lam))


def basis3(tau, lam, a):
    return np.column_stack([np.ones_like(tau), col_kelvin(tau, lam), tau ** a])


def solve_lin(A, y):
    lo = np.array([A0_LO, 0.0, 0.0])
    hi = np.array([COEF_HI, COEF_HI, COEF_HI])
    try:
        c = np.linalg.solve(A.T @ A, A.T @ y)
        if np.all(c >= lo) and np.all(c <= hi):
            d = A @ c - y
            return c, float(d @ d)
    except np.linalg.LinAlgError:
        pass
    r = lsq_linear(A, y, bounds=(lo, hi), method="bvls", lsq_solver="exact", tol=1e-12)
    return r.x, float(r.cost * 2.0)


def profile_at(tau, yy, a):
    def f(l10):
        return solve_lin(basis3(tau, 10.0 ** l10, a), yy)[1]
    res = minimize_scalar(f, bounds=(np.log10(LAM_LO), np.log10(LAM_HI)),
                          method="bounded", options=dict(xatol=1e-9))
    lam = 10.0 ** res.x
    c, rss = solve_lin(basis3(tau, lam, a), yy)
    return lam, c, rss


def free_alpha(tau, yy):
    best = None
    for a in np.linspace(A_LO, A_HI, 120):
        lam, c, rss = profile_at(tau, yy, a)
        if best is None or rss < best[3]:
            best = (a, lam, c, rss)
    a0 = best[0]
    res = minimize_scalar(lambda a: profile_at(tau, yy, a)[2],
                          bounds=(max(A_LO, a0 - 0.2), min(A_HI, a0 + 0.2)),
                          method="bounded", options=dict(xatol=1e-7))
    a = float(res.x)
    lam, c, rss = profile_at(tau, yy, a)
    return a, lam, c, rss


rows = []
for site, path in DATA.items():
    d = pd.read_csv(path, encoding="utf-8-sig")
    t_all = d["t"].values.astype(float)
    e_all = d["strain"].values.astype(float)
    t_fail, e_fail = float(t_all.max()), float(e_all[-1])
    a_full = float(fits[site]["M3_p"][4])
    print(f"\n=== {site}: {len(t_all)} pts, end {t_fail:.1f} d, "
          f"terminal strain {e_fail:.6e}, full-record alpha {a_full:.3f}", flush=True)

    for frac in FRACS:
        k = int(round(frac * len(t_all)))
        t, e = t_all[:k], e_all[:k]
        t0, T = t.min(), t.max() - t.min()
        e0 = e.min()
        de = e.max() - e0
        tau, yy = (t - t0) / T, (e - e0) / de
        target = (e_fail - e0) / de
        a_hat, lam_hat, c_hat, rss_hat = free_alpha(tau, yy)
        horizon = t0 + T * 100.0
        row = dict(site=site, frac=frac, n=k, t_prefix_end=t.max(),
                   true_remain=t_fail - t.max(), alpha_full=a_full,
                   alpha_est=a_hat, rss_est=rss_hat)
        for tag, a in (("est", a_hat), ("fix", a_full)):
            lam, c = (lam_hat, c_hat) if tag == "est" else profile_at(tau, yy, a)[:2]

            def eps(tday, lam=lam, c=c, a=a):
                tt = np.array([(tday - t0) / T])
                return e0 + de * (c[0] + c[1] * col_kelvin(tt, lam)[0] + c[2] * tt[0] ** a)

            if eps(horizon) < e_fail:
                pred, err = np.nan, np.nan
            elif eps(t.max()) >= e_fail:
                pred, err = t.max(), t.max() - t_fail   # crossing inside the prefix
                row[f"flag_{tag}"] = "in-prefix"
            else:
                lo, hi = t.max(), horizon
                for _ in range(200):
                    mid = 0.5 * (lo + hi)
                    if eps(mid) < e_fail:
                        lo = mid
                    else:
                        hi = mid
                pred = 0.5 * (lo + hi)
                err = pred - t_fail
            row[f"t_pred_{tag}"] = pred
            row[f"err_{tag}"] = err
        rows.append(row)
        print(f"  f={frac:.2f} n={k:5d} a_est={a_hat:6.3f} "
              f"err_est={row['err_est']:+9.1f} err_fix={row['err_fix']:+9.1f} "
              f"(true remain {row['true_remain']:.1f} d)", flush=True)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "prefix_dates_all.csv"), index=False, encoding="utf-8-sig")
print("\n-> prefix_dates_all.csv")
print(df[["site", "frac", "n", "alpha_est", "err_est", "err_fix"]].round(2).to_string(index=False))
