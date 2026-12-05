import os
HERE = os.path.dirname(os.path.abspath(__file__))
_DATA = os.environ.get("CREEP_DATA_ROOT", os.path.join(HERE, "..", "data"))
TAB = os.environ.get("MGS_TABLES", os.path.join(HERE, "tables"))
# -*- coding: utf-8 -*-
"""Fig.4 of the MgS manuscript: Delta AIC under three likelihood treatments."""
import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

OUT = os.environ.get("MGS_FIGURES", os.path.join(HERE, "figures"))
os.makedirs(OUT, exist_ok=True)

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 8,
    "axes.linewidth": 0.6,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
})

SITES = ["Gilman", "Gradenbach", "Achoma", "Baijiabao"]
FIXED = [5.03, -9.858e6, -147.8, -7.02e4]
RESID = [5.23, -3078.5, -77.4, -57.7]
THIN = [5.23, -8.45, -77.4, 4.86]

fig, ax = plt.subplots(figsize=(5.2, 3.4))
x = np.arange(len(SITES))
ax.axhline(0, color="k", lw=0.6, zorder=1)
ax.axhspan(-1, 1, color="0.9", lw=0, zorder=0)

for dx, vals, mk, lab, col, ms in [
        (-0.18, FIXED, "o", "noise from first differences", "#b2182b", 6.0),
        (0.00, RESID, "s", "residual scale", "#1f4e79", 5.0),
        (0.18, THIN, "^", "residual scale, thinned", "#2e7d32", 5.5)]:
    ax.plot(x + dx, vals, mk, ls="none", ms=ms, mfc=col, mec=col, label=lab,
            zorder=3, alpha=0.9)

ax.set_yscale("symlog", linthresh=1.0, linscale=0.45)
ax.set_ylim(-3e7, 3e2)
ax.set_xlim(-0.55, 3.55)
ax.set_xticks(x)
ax.set_xticklabels(SITES)
ax.set_ylabel(r"$\Delta\mathrm{AIC}=\mathrm{AIC}_{\mathrm{M3}}-\mathrm{AIC}_{\mathrm{M1}}$")

# keep labels readable: mention sign convention once
ax.text(0.015, 0.03, "M3 preferred", transform=ax.transAxes, fontsize=6.5,
        va="bottom", color="0.35")
ax.text(0.015, 0.93, "M1 preferred", transform=ax.transAxes, fontsize=6.5,
        va="top", color="0.35")

ax.legend(loc="lower right", handletextpad=0.3, borderaxespad=0.3)
fig.tight_layout(pad=0.3)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig_aic.{ext}"), dpi=300)
print("ok")
