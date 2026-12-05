# -*- coding: utf-8 -*-
"""
形状敏感性：以 Achoma 自己的振幅分配构造真值（尾项主导、基线近似线性），
在同一 45 点采样格与同一噪声尺度下检验阶数是否可回收。
真值 y = 0.1201 + 0.3402*K(tau,1e-6) + 0.5801*tau**alpha*
（系数取自 Achoma M3 拟合，lam->0 即线性基线），alpha* in {1.2,2.5,4.5}。
输出 syn_shape_achoma.csv / 屏幕汇总。
"""
import os, numpy as np, pandas as pd, time
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "synthetic_recovery.py"), encoding="utf-8").read()
ns = {"__name__": "synthetic_recovery",
      "__file__": os.path.join(HERE, "synthetic_recovery.py")}
exec(src.split("rows = []")[0], ns)  # 只加载函数与常量，不跑主循环
fit_free, kelvin, ALP = ns["fit_free"], ns["kelvin"], ns["ALP_G"]
CHI2, B = ns["CHI2"], 60
_DATA = os.environ.get("CREEP_DATA_ROOT", os.path.join(HERE, "..", "data"))
d = pd.read_csv(os.path.join(_DATA, "Achoma", "timeseries_clean.csv"))
t = d["t"].values.astype(float)
tau = (t - t.min()) / (t.max() - t.min())
n = tau.size
sigma = 0.0419
A0, A1, A2, LAM = 0.1201, 0.3402, 0.5801, 1e-6
rng = np.random.default_rng(4242)
rows, t0 = [], time.time()
for a_true in (1.2, 2.5, 4.5):
    mu = A0 + A1 * kelvin(tau, LAM) + A2 * tau ** a_true
    for b in range(B):
        ys = mu + rng.normal(0, sigma, n)
        prof, _, ah, (loc, pl, rss) = fit_free(tau, ys)
        thr = rss + CHI2 * rss / (n - 5)
        ok = pl <= thr
        step_l = loc[1] - loc[0]
        j_lo = int(np.argmax(ok)); j_hi = len(ok) - 1 - int(np.argmax(ok[::-1]))
        if ok.any() and not ok.all() and j_lo > 0 and j_hi < len(ok) - 1:
            lo = loc[j_lo - 1] + (thr - pl[j_lo - 1]) / (pl[j_lo] - pl[j_lo - 1]) * step_l
            hi = loc[j_hi] + (thr - pl[j_hi]) / (pl[j_hi + 1] - pl[j_hi]) * step_l
        else:
            rss_g = float(prof.min())
            okc = prof <= rss_g + CHI2 * rss / (n - 5)
            lo, hi = float(ALP[okc].min()), float(ALP[okc].max())
        rows.append(dict(alpha_true=a_true, rep=b, alpha_hat=ah, ci_lo=lo, ci_hi=hi,
                         width=hi - lo, covers=bool(lo <= a_true <= hi)))
    sub = pd.DataFrame([r for r in rows if r["alpha_true"] == a_true])
    print(f"shape a*={a_true:4.2f} med={sub.alpha_hat.median():6.3f} "
          f"q10={sub.alpha_hat.quantile(.1):6.2f} q90={sub.alpha_hat.quantile(.9):6.2f} "
          f"w={sub.width.median():6.2f} cov={sub.covers.mean():4.2f} [{time.time()-t0:5.0f}s]", flush=True)
_OUT = os.environ.get("SYN_OUT", os.path.join(HERE, "results"))
os.makedirs(_OUT, exist_ok=True)
pd.DataFrame(rows).to_csv(os.path.join(_OUT, "syn_shape_achoma.csv"),
                          index=False, encoding="utf-8-sig")
print("done", round(time.time() - t0, 1))
