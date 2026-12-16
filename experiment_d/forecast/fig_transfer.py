# -*- coding: utf-8 -*-
"""Fig. 6: the chain from a bound to a date (Sect. 5.3).

(a) fitted order against the bound on it, four records (Table 4 of the manuscript,
`../bounds/mgs_table4_alpha_cap.csv`); (b) days to a further quarter of the rise
against the same bound, Gradenbach, with the dates spanned by the 95 per cent
profile interval shaded and the arrow spanning the two dates quoted in Sect. 5.3
(1545 d at order cap 2, 1124 d at the fitted 6.169, band 1162-1083 d).

Drawn at 6.3 in wide, the width of \\textwidth, so the printed size equals the
drawn size and the 8 pt labels stay 8 pt.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CAP = pd.read_csv(os.path.join(HERE, "..", "bounds", "mgs_table4_alpha_cap.csv"))
DENSE = pd.read_csv(os.path.join(HERE, "forecast_gradenbach_dense.csv"))

CAPS = [2.0, 3.0, 5.0, 10.0]
SITES = [("Gilman", "o", "k", "-"), ("Gradenbach", "s", "0.2", "-"),
         ("Achoma", "^", "0.5", "--"), ("Baijiabao", "v", "0.72", "-.")]

plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})

fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.45))

# (a) bound -> estimate
ax = axes[0]
for name, mk, col, ls in SITES:
    d = CAP[CAP.site == name].set_index("alpha_cap").loc[CAPS]
    ax.plot(CAPS, d["alpha_hat"], marker=mk, color=col, ls=ls, ms=4, lw=1.0,
            label=name, mfc="w" if col != "k" else "k", mew=0.8)
ax.plot([2, 10], [2, 10], color="0.82", lw=0.7, zorder=0)
ax.text(6.3, 7.6, r"$\hat\alpha=\alpha_{\max}$", fontsize=6.4, color="0.55")
ax.set_xlim(1.85, 11)
ax.set_ylim(0.9, 10.4)
ax.set_ylabel("Fitted order")
ax.set_xlabel("Bound on the order")
ax.set_title("(a) bound to estimate", fontsize=8.5)
ax.legend(fontsize=6.5, frameon=False, loc="upper left", handlelength=1.6,
          borderpad=0.1, labelspacing=0.3)

# (b) bound -> date
ax = axes[1]
dates = [float(np.interp(a0, DENSE["alpha"], DENSE["lead_0.25"]))
         for a0 in [2.0, 3.0, 5.0, 6.169]]
ax.axhspan(1082.7, 1161.9, color="0.87", lw=0, zorder=0)
ax.plot(CAPS, dates, "o-", color="k", ms=4, lw=1.2)
ax.annotate("", xy=(2.0, 1123.9), xytext=(2.0, 1545.2),
            arrowprops=dict(arrowstyle="<->", lw=0.7, color="k",
                            shrinkA=0, shrinkB=0))
ax.text(2.14, 1300, "421 d", fontsize=7.2)
ax.text(4.0, 1128, "95% profile interval", fontsize=6.2, color="0.4")
ax.set_xlim(1.85, 11)
ax.set_ylim(1000, 1600)
ax.set_xlabel("Bound on the order")
ax.set_ylabel(r"Days to a further $\delta=0.25$")
ax.set_title("(b) bound to date", fontsize=8.5)

for ax in axes:
    ax.set_xscale("log")
    ax.set_xticks(CAPS)
    ax.set_xticklabels(["2", "3", "5", "10"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.tick_params(labelsize=7, length=2.5, pad=1.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

fig.tight_layout(pad=0.35, w_pad=1.2)
for ext in ("pdf", "png"):
    out = os.path.join(HERE, f"fig_transfer.{ext}")
    fig.savefig(out, dpi=450)
    print("wrote", out)
