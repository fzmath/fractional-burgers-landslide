# -*- coding: utf-8 -*-
"""Figure 2: profile of the objective in the order for the four records.

The ordinate is (RSS - RSS_min)/sigma_M1^2, so the dashed line at 3.84 is the
95 per cent threshold for one parameter. The dotted line marks alpha = 1 and the
dash-dot line the upper bound used in the original application. Segments above
the frame are not clipped but broken.
"""
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
TAB = os.environ.get("MGS_TABLES", os.path.join(HERE, "tables"))
OUT = os.environ.get("MGS_FIGURES", os.path.join(HERE, "figures"))
os.makedirs(OUT, exist_ok=True)

prof = pd.read_csv(os.path.join(TAB, "alpha_profile_share.csv"))
fits = json.load(open(os.path.join(TAB, "fits_share.json"), encoding="utf-8"))
CAP_ORIG = {"Gilman": 0.999, "Gradenbach": 3.0, "Achoma": 5.0, "Baijiabao": 5.0}
LAB = {"Gilman": r"$\hat\alpha=1.24$",
       "Gradenbach": r"$\hat\alpha>1$ (not reported)",
       "Achoma": r"$\hat\alpha=4.46$",
       "Baijiabao": r"$\hat\alpha=1.24$"}

fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.4))
for ax, site in zip(axes.ravel(), ["Gilman", "Gradenbach", "Achoma", "Baijiabao"]):
    g = prof[prof.site == site]
    s1 = np.sqrt(fits[site]["M1_rss"] / (fits[site]["n"] - 2))
    yv = (g["rss"].values - g["rss"].values.min() + 1e-12) / s1 ** 2
    yv = np.where(yv > 320.0, np.nan, yv)
    ax.plot(g["alpha"], yv, lw=1.3, color="k")
    ax.axhline(3.84, ls="--", lw=0.8, color="0.45")
    ax.axvline(1.0, ls=":", lw=0.8, color="0.45")
    ax.axvline(CAP_ORIG[site], ls="-.", lw=0.9, color="tab:red")
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_ylim(0, 420)
    ax.set_xlim(0.9, 10)
    ax.set_title(site, fontsize=9)
    ax.set_xlabel(r"$\alpha$", fontsize=8)
    ax.set_ylabel(r"$(\mathrm{RSS}-\mathrm{RSS}_{\min})/\hat\sigma_{\mathrm{M1}}^{2}$", fontsize=7)
    ax.tick_params(labelsize=7)
    ax.text(0.03, 0.90, LAB[site], transform=ax.transAxes, fontsize=7,
            bbox=dict(fc="white", ec="none", pad=1.5))
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig_alpha_profile.{ext}"), dpi=300)
print("ok")
