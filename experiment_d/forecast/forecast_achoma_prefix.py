# -*- coding: utf-8 -*-
"""
Achoma 前缀预报检验：唯一一条终点即破坏的记录。

用前 k 比例的观测拟合 M3，外推到"达到全程末值（即破坏时的位移）"的时刻，
与真实破坏时刻（第 90 天）比较。只改 alpha，看预报的破坏日期怎么移动。

输出: forecast_achoma_prefix.csv
"""
import os
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear, minimize_scalar

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.environ.get("CREEP_DATA_ROOT", r"G:\2026分数阶")
OUT = os.environ.get("FORECAST_OUT", _HERE)
CSV = os.path.join(_ROOT, "Achoma", "processed", "timeseries_clean.csv")
A0_LO, COEF_HI = -2.0, 2.0
LAM_LO, LAM_HI = 1e-6, 1e6
A_LO, A_HI = 0.05, 10.0
FRACS = [0.70, 0.80, 0.90]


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
    """alpha 自由：先粗网格定位，再 refine（与正文一致的统一界）。"""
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


d = pd.read_csv(CSV)
t_all = d["t"].values.astype(float)
e_all = d["strain"].values.astype(float)
t_fail = float(t_all.max())
e_fail = float(e_all[-1])
print(f"Achoma: {len(t_all)} pts, t_end={t_fail:.1f} d, terminal strain={e_fail:.6e}\n")

rows = []
for frac in FRACS:
    k = int(round(frac * len(t_all)))
    t, e = t_all[:k], e_all[:k]
    t0, T = t.min(), t.max() - t.min()
    de = e.max() - e.min()
    tau = (t - t0) / T
    yy = e / de
    a_hat, lam_hat, c_hat, rss_hat = free_alpha(tau, yy)
    remain_true = t_fail - t.max()
    print(f"--- prefix {frac:.2f} ({k} pts, through day {t.max():.1f}; "
          f"true remaining {remain_true:.1f} d)  alpha_hat={a_hat:.3f} ---")

    tests = [("free", a_hat)] + [(f"fix {a:.3f}", a) for a in
                                 (2.976, 4.456, 5.000, 6.321)]
    for tag, a in tests:
        if tag == "free":
            lam, c = lam_hat, c_hat
        else:
            lam, c, _ = profile_at(tau, yy, a)

        def eps(tday):
            tt = (tday - t0) / T
            return de * (c[0] + c[1] * col_kelvin(np.array([tt]), lam)[0] + c[2] * tt ** a)

        target = e_fail
        horizon = t0 + T * 100.0          # 再给 100 个前缀时长
        if eps(horizon) < target:
            pred, err = np.nan, np.nan
        else:
            lo, hi = t.max(), horizon
            for _ in range(300):
                mid = 0.5 * (lo + hi)
                if eps(mid) < target:
                    lo = mid
                else:
                    hi = mid
            pred = 0.5 * (lo + hi)
            err = pred - t_fail
        rows.append(dict(frac=frac, n=k, t_prefix_end=t.max(), alpha=float(a), tag=tag,
                         lam=lam, A0=c[0], A1=c[1], A2=c[2], rss=rss_hat,
                         t_pred=pred, err_days=err))
        print(f"   {tag:11s} alpha={a:6.3f} lam={lam:9.3g}  "
              f"predicted failure = {pred:8.1f} d (truth {t_fail:.1f}, "
              f"error {err:+7.1f} d)")

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "forecast_achoma_prefix.csv"), index=False, encoding="utf-8-sig")
print("\n->", os.path.join(OUT, "forecast_achoma_prefix.csv"))
