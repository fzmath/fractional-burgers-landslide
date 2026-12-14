# -*- coding: utf-8 -*-
"""
独立复核 forecast_leadtime.py 与 forecast_achoma_prefix.py：
1) 把 lead_* 的 tau* 代回模型，检查 y(tau*) - (y(1)+delta) 是否为 0；
2) 把 Achoma 前缀的 t_pred 代回模型，检查是否命中破坏位移；
3) 用完全不同的优化器（5 参数 least_squares 多起点）重拟合 Achoma 前缀，
   看自由 alpha 与前缀预报日期是否稳定。
"""
import os
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.environ.get("CREEP_DATA_ROOT", r"G:\2026分数阶")
OUT = os.environ.get("FORECAST_OUT", _HERE)
ACH = os.path.join(_ROOT, "Achoma", "processed", "timeseries_clean.csv")
A0_LO, COEF_HI = -2.0, 2.0
LAM_LO, LAM_HI = 1e-6, 1e6
A_LO, A_HI = 0.05, 10.0
D = {"Gilman": (os.path.join(_ROOT, "Gilman", "preprocessed_data", "timeseries_clean.csv"), 1902.0),
     "Gradenbach": (os.path.join(_ROOT, "AcceleratingCreep", "processed", "timeseries_clean.csv"), 9210.0),
     "Achoma": (ACH, 90.0),
     "Baijiabao": (os.path.join(_ROOT, "白家包", "processed", "timeseries_clean.csv"), 2637.0)}


def K(tau, lam):
    return (1.0 - np.exp(-lam * tau)) / (1.0 - np.exp(-lam))


print("=== 1) lead-time 回代 ===")
d = pd.read_csv(os.path.join(OUT, "forecast_leadtime.csv"), encoding="utf-8-sig")
worst = 0.0
for _, r in d.iterrows():
    for dl, col in ((0.10, "lead_0.10"), (0.25, "lead_0.25"), (0.50, "lead_0.50")):
        if not np.isfinite(r[col]):
            continue
        tau = 1.0 + r[col] / r["T"] if False else 1.0 + (r[col] / D[r["site"]][1])
        y = r["A0"] + r["A1"] * K(tau, r["lam"]) + r["A2"] * tau ** r["alpha"]
        target = r["A0"] + r["A1"] + r["A2"] + dl
        worst = max(worst, abs(y - target))
print(f"  max |y(tau*) - (y(1)+delta)| = {worst:.3e}   (n={len(d)*3} checks)")

print("\n=== 2) Achoma 前缀预报回代 ===")
da = pd.read_csv(os.path.join(OUT, "forecast_achoma_prefix.csv"), encoding="utf-8-sig")
d0 = pd.read_csv(ACH)
e_fail = float(d0["strain"].values[-1])
t_all = d0["t"].values.astype(float)
worst = 0.0
for _, r in da.iterrows():
    if not np.isfinite(r["t_pred"]):
        continue
    k = int(r["n"])
    t, e = t_all[:k], d0["strain"].values[:k]
    t0, T = t.min(), t.max() - t.min()
    de = e.max() - e.min()
    tau = (r["t_pred"] - t0) / T
    eps = de * (r["A0"] + r["A1"] * K(tau, r["lam"]) + r["A2"] * tau ** r["alpha"])
    worst = max(worst, abs(eps - e_fail))
print(f"  max |eps(t_pred) - terminal strain| = {worst:.3e}   (n={len(da)} checks)")

print("\n=== 3) Achoma 前缀：换优化器重拟合（5 参数 least_squares 多起点）===")
for frac in (0.70, 0.80, 0.90):
    k = int(round(frac * len(d0)))
    t, e = t_all[:k], d0["strain"].values[:k]
    t0, T = t.min(), t.max() - t.min()
    de = e.max() - e.min()
    tau = (t - t0) / T
    yy = e / de
    noise = max(float(np.std(np.diff(yy)) / np.sqrt(2.0)), 1e-12)

    def resid(p):
        return (p[0] + p[1] * K(tau, p[3]) + p[2] * tau ** p[4] - yy) / noise

    lo = np.array([A0_LO, 0.0, 0.0, LAM_LO, A_LO])
    hi = np.array([COEF_HI, COEF_HI, COEF_HI, LAM_HI, A_HI])
    sols = []
    for a0 in (0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0):
        for l0 in (1e-3, 0.1, 1.0, 10.0, 100.0):
            p0 = np.clip([0.0, 0.8, 0.2, l0, a0], lo, hi)
            s = least_squares(resid, p0, bounds=(lo, hi), xtol=1e-13,
                              ftol=1e-13, max_nfev=4000)
            sols.append((float(np.sum(s.fun ** 2)), s.x))
    sols.sort(key=lambda z: z[0])
    best_rss, bx = sols[0]
    alphas = sorted({round(float(x[4]), 3) for r, x in sols if r < best_rss * 1.001})
    print(f"  frac={frac:.2f}  best rss(标准ised)={best_rss:.6f}  "
          f"alpha={bx[4]:.3f} lam={bx[3]:.3g} A=[{bx[0]:.4f},{bx[1]:.4f},{bx[2]:.4f}]")
    print(f"           起点间 alpha 变动范围（rss 差 <0.1%）: {alphas}")
