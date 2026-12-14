# -*- coding: utf-8 -*-
"""
把"界决定估计"翻译成时间：同一记录、同一模型，只改 alpha（连同其界），
外推"再走完观测总升幅的 delta"需要多少天。

模型（与 unified_bounds_share.py 完全一致，参数化为末端份额）：
  tau = (t-t0)/T, y = strain/de
  M3: y = A0 + A1*(1-e^{-lam*tau})/(1-e^{-lam}) + A2*tau^alpha

做法：
  对给定 alpha，在 log10(lam) 上最小化 RSS（A 由有界线性最小二乘精确解出，
  界与正文完全相同），得到该 alpha 下的剖面最优参数；然后向前外推到
  y 超过 y(1)+delta 的时刻 tau*，换算成天数 (tau*-1)*T。
  若在 tau <= 1+10（即再给 10 个记录时长）内不出现，记为 censored。

输出: forecast_leadtime.csv
"""
import os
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
HORIZON = 10.0          # 外推上限：再给 10 个记录时长
DELTAS = [0.10, 0.25, 0.50]

# 每个记录要考察的 alpha：界的阶梯 + 已发表的取值 + 95% 区间端点
ALPHAS = {
    "Gilman":     [0.05, 0.60, 1.237, 1.60, 2.00, 10.00],
    "Gradenbach": [2.000, 3.000, 3.125, 5.000, 6.169, 10.00],
    "Achoma":     [2.976, 4.456, 5.000, 6.321],
    "Baijiabao":  [1.137, 1.241, 1.388, 2.000, 5.000],
}


def col_kelvin(tau, lam):
    return (1.0 - np.exp(-lam * tau)) / (1.0 - np.exp(-lam))


def basis3(tau, lam, a):
    return np.column_stack([np.ones_like(tau), col_kelvin(tau, lam), tau ** a])


def solve_lin(A, y):
    lo = np.array([A0_LO, 0.0, 0.0])[: A.shape[1]]
    hi = np.array([COEF_HI, COEF_HI, COEF_HI])[: A.shape[1]]
    try:
        c = np.linalg.solve(A.T @ A, A.T @ y)
        if np.all(c >= lo) and np.all(c <= hi):
            d = A @ c - y
            return c, float(d @ d)
    except np.linalg.LinAlgError:
        pass
    r = lsq_linear(A, y, bounds=(lo, hi), method="bvls",
                   lsq_solver="exact", tol=1e-12)
    return r.x, float(r.cost * 2.0)


def profile_at(tau, yy, a):
    """固定 alpha，最小化 RSS 求 lam 与 A。"""
    def f(l10):
        lam = 10.0 ** l10
        return solve_lin(basis3(tau, lam, a), yy)[1]
    res = minimize_scalar(f, bounds=(np.log10(LAM_LO), np.log10(LAM_HI)),
                          method="bounded", options=dict(xatol=1e-9))
    lam = 10.0 ** res.x
    c, rss = solve_lin(basis3(tau, lam, a), yy)
    return lam, c, rss


def lead_time(tau, A0, A1, A2, lam, a, delta, horizon=HORIZON):
    """从 tau=1 起，y 再上升 delta 所需的天数比例 (tau*-1)；越界返回 None。"""
    base = A0 + A1 * col_kelvin(np.array([1.0]), lam)[0] + A2

    def g(t):
        return A0 + A1 * col_kelvin(np.array([t]), lam)[0] + A2 * t ** a - base - delta

    if g(1.0 + horizon) < 0:
        return None
    lo, hi = 1.0, 1.0 + horizon
    for _ in range(200):                     # 二分，y(tau) 单调增
        mid = 0.5 * (lo + hi)
        if g(mid) < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi) - 1.0


rows = []
for site, path in DATA.items():
    d = pd.read_csv(path)
    t = d["t"].values.astype(float)
    y = d["strain"].values.astype(float)
    T = float(t.max() - t.min())
    de = float(y.max() - y.min())
    tau = (t - t.min()) / T
    yy = y / de
    rss_m1 = solve_lin(np.column_stack([np.ones_like(tau), tau]), yy)[1]
    s1sq = rss_m1 / (len(t) - 2)
    for a in ALPHAS[site]:
        lam, c, rss = profile_at(tau, yy, a)
        rec = dict(site=site, alpha=a, lam=lam, A0=c[0], A1=c[1], A2=c[2], rss=rss)
        for dl in DELTAS:
            lt = lead_time(tau, c[0], c[1], c[2], lam, a, dl)
            rec[f"lead_{dl:.2f}"] = np.nan if lt is None else lt * T
            rec[f"leadT_{dl:.2f}"] = np.nan if lt is None else lt
        rows.append(rec)
        print(f"{site:11s} a={a:6.3f} lam={lam:9.3g} A=[{c[0]:7.4f},{c[1]:7.4f},{c[2]:7.4f}] "
              f"lead0.10={rec['lead_0.10']:9.1f}d  lead0.25={rec['lead_0.25']:9.1f}d  "
              f"lead0.50={rec['lead_0.50']:9.1f}d", flush=True)

df = pd.DataFrame(rows)
# 剖面偏差以该记录的 M3 残差方差为单位（与正文 alpha 剖面图同一口径）
df["dchi2"] = np.nan
for site in df["site"].unique():
    m = df["site"] == site
    rss_min = df.loc[m, "rss"].min()
    rows_n = {"Gilman": 62, "Gradenbach": 6746, "Achoma": 45, "Baijiabao": 2238}[site]
    df.loc[m, "dchi2"] = (df.loc[m, "rss"] - rss_min) / (rss_min / (rows_n - 5))
df.to_csv(os.path.join(OUT, "forecast_leadtime.csv"), index=False, encoding="utf-8-sig")
print("\n->", os.path.join(OUT, "forecast_leadtime.csv"))
