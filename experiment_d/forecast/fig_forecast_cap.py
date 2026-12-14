# -*- coding: utf-8 -*-
"""
图 5：界与日期。
(a) Gradenbach：给定 alpha，剖面最优后外推"再走完总升幅的 10%/25%/50%"所需天数，
    阴影为 10%-50% 带，实线为 25%；三条虚线为表 4 的上界。
(b) Achoma：前缀越长，预报的破坏日期误差越小；比较"从前缀自由估计 alpha"与
    "把 alpha 固定在全程剖面值 4.456"。
扫格结果缓存于 forecast_gradenbach_dense.csv，删掉该文件即重算。
输出 figures/fig_forecast_cap.pdf / .png
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import lsq_linear, minimize_scalar

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.environ.get("CREEP_DATA_ROOT", r"G:\2026分数阶")
OUT = os.environ.get("FORECAST_OUT", _HERE)
FIG = os.environ.get("FORECAST_FIG_OUT", _HERE)
CSV = os.path.join(_ROOT, "AcceleratingCreep", "processed", "timeseries_clean.csv")
DENSE = os.path.join(OUT, "forecast_gradenbach_dense.csv")
A0_LO, COEF_HI = -2.0, 2.0
LAM_LO, LAM_HI = 1e-6, 1e6
DELTAS = (0.10, 0.25, 0.50)
CAPS = [3.0, 5.0, 6.169]


def K(tau, lam):
    return (1.0 - np.exp(-lam * tau)) / (1.0 - np.exp(-lam))


def basis(tau, lam, a):
    return np.column_stack([np.ones_like(tau), K(tau, lam), tau ** a])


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


def profile(tau, yy, a):
    res = minimize_scalar(lambda l: solve_lin(basis(tau, 10.0 ** l, a), yy)[1],
                          bounds=(np.log10(LAM_LO), np.log10(LAM_HI)),
                          method="bounded", options=dict(xatol=1e-9))
    lam = 10.0 ** res.x
    c, rss = solve_lin(basis(tau, lam, a), yy)
    return lam, c, rss


def lead(c, lam, a, delta, horizon=10.0):
    base = c[0] + c[1] + c[2]
    f = lambda t: c[0] + c[1] * K(np.array([t]), lam)[0] + c[2] * t ** a - base - delta
    if f(1.0 + horizon) < 0:
        return np.nan
    lo, hi = 1.0, 1.0 + horizon
    for _ in range(200):
        m = 0.5 * (lo + hi)
        if f(m) < 0:
            lo = m
        else:
            hi = m
    return 0.5 * (lo + hi) - 1.0


if os.path.exists(DENSE):
    dg = pd.read_csv(DENSE, encoding="utf-8-sig")
    print("dense grid loaded from cache")
else:
    d = pd.read_csv(CSV)
    t = d["t"].values.astype(float)
    e = d["strain"].values.astype(float)
    t0, T, de = t.min(), t.max() - t.min(), e.max() - e.min()
    tau, yy = (t - t0) / T, e / de
    rows = []
    for a in np.round(np.arange(2.0, 8.01, 0.2), 3):
        lam, c, rss = profile(tau, yy, a)
        rec = dict(alpha=float(a), lam=lam, A0=c[0], A1=c[1], A2=c[2], rss=rss)
        for dl in DELTAS:
            rec[f"lead_{dl:.2f}"] = lead(c, lam, a, dl) * T
        rows.append(rec)
        print(f"a={a:5.2f} lead25={rec['lead_0.25']:8.1f} d", flush=True)
    dg = pd.DataFrame(rows)
    dg.to_csv(DENSE, index=False, encoding="utf-8-sig")

da = pd.read_csv(os.path.join(OUT, "forecast_achoma_prefix.csv"), encoding="utf-8-sig")

fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))

ax = axes[0]
ax.fill_between(dg["alpha"], dg["lead_0.10"], dg["lead_0.50"],
                color="0.87", lw=0, label=r"$\delta=0.10$ to $0.50$")
ax.plot(dg["alpha"], dg["lead_0.25"], color="k", lw=1.6, label=r"$\delta=0.25$")
for cap in CAPS:
    ax.axvline(cap, color="0.35", ls=(0, (4, 2)), lw=0.8)
for cap, lab in ((3.0, r"$\alpha_{\rm max}\,3$"), (5.0, r"$\alpha_{\rm max}\,5$"), (6.169, r"$\alpha_{\rm max}\,10$")):
    ax.text(cap - 0.06, 355, lab, fontsize=6.5, color="0.35", ha="right", va="bottom")
ax.set_xlabel(r"Order $\alpha$", fontsize=8)
ax.set_ylabel(r"Days to a further rise of $\delta$", fontsize=8)
ax.set_title("(a) Gradenbach, 9210 d, 6746 epochs", fontsize=8.5)
ax.set_xlim(2, 8)
ax.set_ylim(300, 3050)
ax.tick_params(labelsize=7)
ax.legend(fontsize=6.5, frameon=False, loc="upper right")

ax = axes[1]
free = da[da["tag"] == "free"].sort_values("frac")
fixed = da[da["tag"].str.startswith("fix 4.456")].sort_values("frac")
ax.axhline(0.0, color="k", lw=1.0)
ax.plot(free["t_prefix_end"], free["err_days"], "o-", color="k", ms=4, lw=1.2,
        label="order estimated from the prefix")
ax.plot(fixed["t_prefix_end"], fixed["err_days"], "s--", color="0.45", ms=4, lw=1.2,
        label=r"order fixed at 4.456")
for (off, (_, r)) in zip(((-32, 7), (7, -15), (6, 8)), free.iterrows()):
    ax.annotate(rf"$\hat\alpha={r['alpha']:.2f}$",
                (r["t_prefix_end"], r["err_days"]), textcoords="offset points",
                xytext=off, fontsize=6.5)
ax.set_xlabel("Last day used (record ends at 90 d)", fontsize=8)
ax.set_ylabel("Forecast error (d); 0 = correct", fontsize=8)
ax.set_title("(b) Achoma, 45 epochs, failure at 90 d", fontsize=8.5)
ax.set_xlim(62, 87)
ax.set_ylim(-7, 21)
ax.tick_params(labelsize=7)
ax.legend(fontsize=6.5, frameon=False, loc="lower left")

fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIG, f"fig_forecast_cap.{ext}"), dpi=300)
print("saved ->", os.path.join(FIG, "fig_forecast_cap.pdf"))
