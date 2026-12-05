# -*- coding: utf-8 -*-
"""
Experiment D - synthetic recovery of a known order.

The truth is shared by every design:

    y(tau) = 0.6*(1-exp(-2*tau))/(1-exp(-2)) + 0.4*tau**alpha*
    => y(0)=0, y(1)=1, A0=0, A1=0.6, A2=0.4, lambda=2, alpha* in {1.2, 2.5, 4.5}

so that only the design differs between blocks: the sampling grid of each record,
its residual noise scale, and its error structure (white, or a moving-block
resample of that record's own M3 residuals). A uniform 4000-epoch control checks
that the estimator itself is sound.

Inversion protocol: alpha grid (120 points, 0.05-10) x lambda grid (41 points,
1e-6-1e6, 0.3 decade) solved as bounded linear least squares, lambda refined per
alpha by golden section, alpha then refined continuously with bounded
least_squares; the 95 per cent profile interval uses
RSS <= RSS_min + 3.841*sigma_hat^2, resolved on a local fine grid.

Outputs (results/): synthetic_recovery.csv (per replicate), synthetic_summary.csv.
Runtime: about 24 min for 60 replicates x 21 cells on a laptop.

Usage:
    python synthetic_recovery.py                 # full run, reproduces Table 6
    python synthetic_recovery.py --reps 2 --sites Control   # smoke test
"""
import json, os, time
import numpy as np
import pandas as pd
from scipy.optimize import least_squares, lsq_linear

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("SYN_OUT", os.path.join(HERE, "results"))
_DATA = os.environ.get("CREEP_DATA_ROOT", os.path.join(HERE, "..", "data"))

# record -> (csv path, block length in days; 0 = white noise only)
REC = {
    "Gilman": (os.path.join(_DATA, "Gilman", "timeseries_clean.csv"), 0),
    "Gradenbach": (os.path.join(_DATA, "Gradenbach", "timeseries_clean.csv"), 205),
    "Achoma": (os.path.join(_DATA, "Achoma", "timeseries_clean.csv"), 0),
    "Baijiabao": (os.path.join(_DATA, "Baijiabao", "timeseries_clean.csv"), 76),
}
ALPHA_TRUE = [1.2, 2.5, 4.5]
A_LO, A_HI, A0_LO, COEF_HI, LAM_LO, LAM_HI = 0.05, 10.0, -2.0, 2.0, 1e-6, 1e6
LAM_G = np.logspace(-6, 6, 41)
ALP_G = np.linspace(0.05, 10, 120)
CHI2 = 3.841
B = 60          # may be overridden by --reps; the published run uses 60
rng = np.random.default_rng(20261206)
FITS = os.path.join(HERE, "fits_share.json")
fits = json.load(open(FITS, encoding="utf-8"))

A1_T, A2_T, LAM_T = 0.6, 0.4, 2.0


def kelvin(tau, lam):
    return (1 - np.exp(-lam * tau)) / (1 - np.exp(-lam))


def design(tau, lam, a):
    return np.column_stack([np.ones_like(tau), kelvin(tau, lam), tau ** a])


def solve_lin(A, y):
    lo = np.array([A0_LO, 0., 0.])[:A.shape[1]]
    hi = np.full(A.shape[1], COEF_HI)
    try:
        c = np.linalg.solve(A.T @ A, A.T @ y)
        if np.all(c >= lo - 1e-12) and np.all(c <= hi + 1e-12):
            d = A @ c - y
            return c, float(d @ d)
    except np.linalg.LinAlgError:
        pass
    r = lsq_linear(A, y, bounds=(lo, hi), method="bvls", lsq_solver="exact", tol=1e-12)
    return r.x, float(r.cost * 2)


_LO = (A0_LO, 0.0, 0.0)
_HI = (COEF_HI, COEF_HI, COEF_HI)


def _rss_box(S11, S12, S13, S22, S23, S33, b1, b2, b3, yty):
    """3 参数带盒约束最小二乘的 RSS（枚举面，纯标量）。"""
    S = ((S11, S12, S13), (S12, S22, S23), (S13, S23, S33))
    b = (b1, b2, b3)
    best = np.inf
    for fs in ((0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)):
        k = len(fs)
        if k == 1:
            i = fs[0]
            if S[i][i] <= 1e-14:
                continue
            c = (b[i] / S[i][i],)
        elif k == 2:
            i, j = fs
            det = S[i][i] * S[j][j] - S[i][j] * S[j][i]
            if abs(det) <= 1e-16:
                continue
            c = ((b[i] * S[j][j] - S[i][j] * b[j]) / det,
                 (S[i][i] * b[j] - S[j][i] * b[i]) / det)
        else:
            det = (S11 * (S22 * S33 - S23 * S23) - S12 * (S12 * S33 - S23 * S13)
                   + S13 * (S12 * S23 - S22 * S13))
            if abs(det) <= 1e-16:
                continue
            c = (((b1 * (S22 * S33 - S23 * S23) - S12 * (b2 * S33 - S23 * b3)
                   + S13 * (b2 * S23 - S22 * b3)) / det),
                 ((S11 * (b2 * S33 - b3 * S23) - b1 * (S12 * S33 - S23 * S13)
                   + S13 * (S12 * b3 - b2 * S13)) / det),
                 ((S11 * (S22 * b3 - b2 * S23) - S12 * (S12 * b3 - b2 * S13)
                   + b1 * (S12 * S23 - S22 * S13)) / det))
        ok = True
        for i, v in zip(fs, c):
            if v < _LO[i] - 1e-10 or v > _HI[i] + 1e-12:
                ok = False
                break
        if not ok:
            continue
        r = yty - sum(b[i] * v for i, v in zip(fs, c))
        if r < best:
            best = r
    return best


def fit_free(tau, y):
    """alpha x lam 剖面：lam 向量化粗网格 + 黄金分割精修，有界线性最小二乘。"""
    n = tau.size
    sy, yty = float(y.sum()), float(y @ y)
    gr = np.log(LAM_G)
    lo_g, hi_g = gr[0], gr[-1]
    Kmat = (1.0 - np.exp(-np.outer(tau, LAM_G))) / (1.0 - np.exp(-LAM_G))[None, :]
    sK = Kmat.sum(0)
    Ky = Kmat.T @ y
    KtK = Kmat.T @ Kmat
    prof = np.empty(ALP_G.size)
    lam_best = np.empty(ALP_G.size)

    def rss_one(a, p, PP, sP, Py, K, sKj, Kyj, KKj, KPj):
        return _rss_box(n, sKj, sP, KKj, KPj, PP, sy, Kyj, Py, yty)

    for i, a in enumerate(ALP_G):
        p = tau ** a
        PP, sP, Py = float(p @ p), float(p.sum()), float(p @ y)
        KP = Kmat.T @ p
        vals = np.empty(LAM_G.size)
        for j in range(LAM_G.size):
            vals[j] = _rss_box(n, sK[j], sP, KtK[j, j], KP[j], PP,
                               sy, Ky[j], Py, yty)
        j0 = int(np.argmin(vals))
        left, right = gr[max(j0 - 1, 0)], gr[min(j0 + 1, gr.size - 1)]
        g1, g2 = right - 0.618 * (right - left), left + 0.618 * (right - left)

        def f(g):
            K = kelvin(tau, np.exp(g))
            return _rss_box(n, K.sum(), sP, K @ K, K @ p, PP, sy, K @ y, Py, yty)

        f1, f2 = f(g1), f(g2)
        for _ in range(9):
            if f1 < f2:
                right, g2, f2 = g2, g1, f1
                g1 = right - 0.618 * (right - left); f1 = f(g1)
            else:
                left, g1, f1 = g1, g2, f2
                g2 = left + 0.618 * (right - left); f2 = f(g2)
        if vals[j0] <= min(f1, f2):
            prof[i], lam_best[i] = vals[j0], LAM_G[j0]
        else:
            prof[i] = min(f1, f2)
            lam_best[i] = np.exp(g1 if f1 < f2 else g2)
    i0 = int(np.argmin(prof))
    a0, l0 = ALP_G[i0], lam_best[i0]
    c0 = solve_lin(design(tau, l0, a0), y)[0]
    s = least_squares(lambda q: design(tau, q[3], q[4]) @ q[:3] - y,
                      np.array([*c0, l0, a0]),
                      bounds=(np.array([A0_LO, 0, 0, LAM_LO, A_LO]),
                              np.array([COEF_HI, COEF_HI, COEF_HI, LAM_HI, A_HI])),
                      xtol=1e-12, ftol=1e-12, max_nfev=2000)
    a_r, lam_r = float(s.x[4]), float(s.x[3])
    rss_r = float(np.sum(s.fun ** 2))
    # 局部细网格：分辨窄剖面
    half = 6 * (ALP_G[1] - ALP_G[0])
    loc = np.linspace(max(A_LO, a_r - half), min(A_HI, a_r + half), 81)
    prof_loc = np.empty(loc.size)
    g_lo0 = max(np.log(LAM_LO), np.log(lam_r) - np.log(6.0))
    g_hi0 = min(np.log(LAM_HI), np.log(lam_r) + np.log(6.0))
    for i, a in enumerate(loc):
        p = tau ** a
        PP, sP, Py = float(p @ p), float(p.sum()), float(p @ y)
        g_lo, g_hi = g_lo0, g_hi0
        w1, w2 = g_hi - 0.618 * (g_hi - g_lo), g_lo + 0.618 * (g_hi - g_lo)

        def fl(g, p=p, PP=PP, sP=sP, Py=Py):
            K = kelvin(tau, np.exp(g))
            return _rss_box(n, K.sum(), sP, K @ K, K @ p, PP, sy, K @ y, Py, yty)

        f1, f2 = fl(w1), fl(w2)
        for _ in range(14):
            if f1 < f2:
                g_hi, w2, f2 = w2, w1, f1
                w1 = g_hi - 0.618 * (g_hi - g_lo); f1 = fl(w1)
            else:
                g_lo, w1, f1 = w1, w2, f2
                w2 = g_lo + 0.618 * (g_hi - g_lo); f2 = fl(w2)
        prof_loc[i] = min(f1, f2)
    return prof, lam_best, a_r, (loc, prof_loc, rss_r)


def block_resample(res, L, n, rng):
    if L <= 1:
        return rng.choice(res, size=n, replace=True)
    nb = int(np.ceil(n / L))
    starts = rng.integers(0, res.size - L + 1, size=nb)
    return np.concatenate([res[s:s + L] for s in starts])[:n]


designs = {}
for site, (path, Ld) in REC.items():
    if not os.path.exists(path):
        print(f"[skip] {site}: {path} not found "
              f"(Baijiabao is NCDC-restricted; request it and place the file there)", flush=True)
        continue
    d = pd.read_csv(path)
    t = d["t"].values.astype(float); y = d["strain"].values.astype(float)
    T = t.max() - t.min(); de = y.max() - y.min()
    tau = (t - t.min()) / T
    n = t.size
    st = fits[site]
    A0, A1, A2, lm, ah = st["M3_p"]
    res = (y / de) - (A0 + A1 * kelvin(tau, lm) + A2 * tau ** ah)
    res = res - res.mean()
    sigma = float(np.sqrt(np.sum(res ** 2) / (n - 5)))
    L = int(round(Ld / np.median(np.diff(t)))) if Ld else 1
    designs[site] = dict(tau=tau, n=n, sigma=sigma, res=res / res.std(ddof=1), L=L)

# 对照组
designs["Control"] = dict(tau=np.linspace(0, 1, 4000), n=4000, sigma=0.002,
                          res=None, L=1)

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=B,
                    help="replicates per cell (default 60, the value used for Table 6)")
    ap.add_argument("--sites", nargs="*", default=None,
                    help="restrict to these designs, e.g. --sites Control Achoma")
    args = ap.parse_args()
    B = args.reps
    if args.sites:
        for k in list(designs):
            if k not in args.sites:
                designs.pop(k)
    os.makedirs(OUT, exist_ok=True)

MODES = {"Gilman": ["white"], "Achoma": ["white"], "Control": ["white"],
         "Gradenbach": ["white", "block"], "Baijiabao": ["white", "block"]}

rows = []
t0 = time.time()
for site, cfg in designs.items():
    tau, n, sigma = cfg["tau"], cfg["n"], cfg["sigma"]
    for mode in MODES[site]:
        for a_true in ALPHA_TRUE:
            mu = A1_T * kelvin(tau, LAM_T) + A2_T * tau ** a_true
            for b in range(B):
                if mode == "white":
                    eps = rng.normal(0.0, sigma, n)
                else:
                    eps = block_resample(cfg["res"], cfg["L"], n, rng) * sigma
                ys = mu + eps
                prof, lam_b, ah, (loc, prof_loc, rss_r) = fit_free(tau, ys)
                i0 = int(np.argmin(prof))
                rss_min = float(prof[i0])
                sg2 = rss_r / (n - 5)
                thr = rss_r + CHI2 * sg2
                step = ALP_G[1] - ALP_G[0]
                step_l = loc[1] - loc[0]
                ok = prof_loc <= thr
                j_lo = int(np.argmax(ok)) if ok.any() else 0
                j_hi = int(len(ok) - 1 - np.argmax(ok[::-1])) if ok.any() else -1
                if ok.any() and not ok.all() and j_lo > 0 and j_hi < len(ok) - 1:
                    lo = (loc[j_lo - 1] + (thr - prof_loc[j_lo - 1])
                          / (prof_loc[j_lo] - prof_loc[j_lo - 1]) * step_l)
                    hi = (loc[j_hi] + (thr - prof_loc[j_hi])
                          / (prof_loc[j_hi + 1] - prof_loc[j_hi]) * step_l)
                else:
                    okc = prof <= (rss_min + CHI2 * sg2)
                    j_lo, j_hi = int(np.argmax(okc)), int(len(okc) - 1 - np.argmax(okc[::-1]))
                    lo = (ALP_G[j_lo - 1] + (thr - prof[j_lo - 1])
                          / (prof[j_lo] - prof[j_lo - 1]) * step) if j_lo > 0 else float(ALP_G[0])
                    hi = (ALP_G[j_hi] + (thr - prof[j_hi])
                          / (prof[j_hi + 1] - prof[j_hi]) * step) if j_hi < len(prof) - 1 else float(ALP_G[-1])
                rows.append(dict(site=site, mode=mode, n=n, sigma=sigma, alpha_true=a_true,
                                 rep=b, alpha_hat=ah, ci_lo=lo, ci_hi=hi,
                                 width=hi - lo, rss_min=rss_min,
                                 covers=bool(lo - 1e-9 <= a_true <= hi + 1e-9),
                                 at_upper=bool(ah > A_HI - 0.05)))
            sub = pd.DataFrame([r for r in rows if r["site"] == site and r["mode"] == mode
                                and abs(r["alpha_true"] - a_true) < 1e-9])
            print(f"{site:11s} {mode:5s} a*={a_true:4.2f} med={sub.alpha_hat.median():6.3f} "
                  f"w={sub.width.median():6.2f} cov={sub.covers.mean():4.2f} "
                  f"[{time.time()-t0:6.1f}s]", flush=True)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "synthetic_recovery.csv"), index=False, encoding="utf-8-sig")
summ = (df.groupby(["site", "mode", "n", "alpha_true"])
          .agg(median=("alpha_hat", "median"),
               q10=("alpha_hat", lambda s: s.quantile(0.10)),
               q90=("alpha_hat", lambda s: s.quantile(0.90)),
               ci_width=("width", "median"),
               coverage=("covers", "mean"),
               at_upper=("at_upper", "mean"),
               reps=("alpha_hat", "size")).reset_index())
summ.to_csv(os.path.join(OUT, "synthetic_summary.csv"), index=False, encoding="utf-8-sig")
pd.set_option("display.width", 220)
print()
print(summ.round(3).to_string(index=False))
print("done", round(time.time() - t0, 1), "s")
