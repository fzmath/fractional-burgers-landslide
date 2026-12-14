# -*- coding: utf-8 -*-
"""按最终口径重绘 alpha 剖面图：Gradenbach 不标数值（其估计由记录末段决定）。"""
import json, os, pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.environ.get("BOUNDS_OUT", os.path.dirname(os.path.abspath(__file__)))
HERE = pathlib.Path(__file__).resolve().parent
prof = pd.read_csv(os.path.join(OUT, "alpha_profile_share.csv"))
fits = json.load(open(HERE.parent / "fits_share.json", encoding="utf-8"))
CAP_ORIG = {"Gilman": 0.999, "Gradenbach": 3.0, "Achoma": 5.0, "Baijiabao": 5.0}
LAB = {"Gilman": r"$\hat\alpha=1.24$",
       "Gradenbach": r"$\hat\alpha>5$ (not reported)",
       "Achoma": r"$\hat\alpha=4.46$",
       "Baijiabao": r"$\hat\alpha=1.24$"}

fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.4))
for ax, site in zip(axes.ravel(), ["Gilman", "Gradenbach", "Achoma", "Baijiabao"]):
    g = prof[prof.site == site]
    # 95 per cent cut read on the residual variance of the fractional model, which is
    # the larger model and therefore the one Wilks' theorem refers to; with this scale
    # the drawn crossings equal the quoted intervals (Achoma 2.976-6.321, width 3.34;
    # Baijiabao 1.137-1.388, width 0.25; Gradenbach 5.819-6.572, width 0.75).
    s3 = np.sqrt(g["rss"].values.min() / (fits[site]["n"] - 5))
    yv = (g["rss"].values - g["rss"].values.min() + 1e-12) / s3 ** 2
    yv = np.where(yv > 320.0, np.nan, yv)   # 超出坐标框的段直接断开，不画、不截平
    ax.plot(g["alpha"], yv, lw=1.3, color="k")
    ax.axhline(3.84, ls="--", lw=0.8, color="0.45")
    ax.axvline(1.0, ls=":", lw=0.8, color="0.45")
    ax.axvline(CAP_ORIG[site], ls="-.", lw=0.9, color="tab:red")
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_ylim(0, 420)
    ax.set_xlim(0.9, 10)
    ax.set_title(site, fontsize=9)
    ax.set_xlabel(r"$\alpha$", fontsize=8)
    ax.set_ylabel(r"$(\mathrm{RSS}-\mathrm{RSS}_{\min})/\hat\sigma_{\mathrm{M3}}^{2}$", fontsize=7)
    ax.tick_params(labelsize=7)
    ax.text(0.03, 0.90, LAB[site], transform=ax.transAxes, fontsize=7,
            bbox=dict(fc="white", ec="none", pad=1.5))
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig_alpha_profile.{ext}"), dpi=300)
print("ok")

