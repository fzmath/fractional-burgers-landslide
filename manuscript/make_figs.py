import os
HERE = os.path.dirname(os.path.abspath(__file__))
_DATA = os.environ.get("CREEP_DATA_ROOT", os.path.join(HERE, "..", "data"))
TAB = os.environ.get("MGS_TABLES", os.path.join(HERE, "tables"))
# -*- coding: utf-8 -*-
"""Build Fig.1 (records) and Fig.2 (fits and residuals) for the MgS manuscript.

All curves are reconstructed from fits_share.json, i.e. in the dimensionless
share parameterisation y = A0 + A1*(1-exp(-lam*tau))/(1-exp(-lam)) + A2*tau**alpha,
tau=(t-t0)/T, y=strain/dE.
"""
import json, os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

OUT = os.environ.get("MGS_FIGURES", os.path.join(HERE, "figures"))
os.makedirs(OUT, exist_ok=True)
DATA = {
    "Gilman":     os.path.join(_DATA, "Gilman", "timeseries_clean.csv"),
    "Gradenbach": os.path.join(_DATA, "Gradenbach", "timeseries_clean.csv"),
    "Achoma":     os.path.join(_DATA, "Achoma", "timeseries_clean.csv"),
    "Baijiabao":  os.path.join(_DATA, "Baijiabao", "timeseries_clean.csv"),
}
FITS = os.path.join(TAB, "fits_share.json")

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 8,
    "axes.linewidth": 0.6,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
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

C_DATA = "0.55"
C_M1 = "#1f4e79"
C_M2 = "#7f7f7f"
C_M3 = "#b2182b"


def load(site):
    d = pd.read_csv(DATA[site])
    t = d.iloc[:, 0].to_numpy(float)
    y = d.iloc[:, 1].to_numpy(float)
    o = np.argsort(t)
    return t[o], y[o]


def kelvin(tau, lam):
    den = 1.0 - np.exp(-lam)
    return (1.0 - np.exp(-lam * tau)) / den


def m1(p, tau):
    return p[0] + p[1] * tau


def m2(p, tau, lam):
    return p[0] + p[1] * kelvin(tau, lam)


def m3(p, tau):
    A0, A1, A2, lam, a = p
    return A0 + A1 * kelvin(tau, lam) + A2 * tau ** a


def main():
    fits = json.load(open(FITS, encoding="utf-8"))
    sites = list(DATA)

    # ---------------- Fig.1 records ----------------
    fig, axes = plt.subplots(2, 2, figsize=(6.85, 4.35))
    for ax, s, tag in zip(axes.ravel(), sites, "abcd"):
        t, y = load(s)
        n_obs = len(t)
        dt = np.diff(t)
        gaps = np.where(dt > max(20.0 * np.median(dt), 30.0))[0] + 1
        if len(gaps):
            t = np.insert(t, gaps, np.nan)
            y = np.insert(y.astype(float), gaps, np.nan)
        ax.plot(t, y, "-", lw=0.9, color="k")
        ax.plot(t, y, "o", ms=1.1, mfc="none", mec=C_M1, mew=0.5)
        ax.set_xlabel("$t$ (d)")
        ax.set_ylabel("strain")
        if s == "Gilman":
            ax.set_ylim(0, max(y) * 1.15)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
        ax.text(0.035, 0.93, f"({tag}) {s}", transform=ax.transAxes, fontsize=7.5, va="top")
        ax.set_title(f"$n={n_obs}$", fontsize=7, pad=2)
    fig.tight_layout(pad=0.4, h_pad=1.0, w_pad=1.2)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_records.{ext}"), dpi=300)
    plt.close(fig)

    # ---------------- Fig.2 fits ----------------
    fig, axes = plt.subplots(4, 2, figsize=(6.85, 8.2),
                             gridspec_kw=dict(width_ratios=[1.0, 1.0], wspace=0.32, hspace=0.55))
    for i, s in enumerate(sites):
        t, y = load(s)
        st = fits[s]
        T, de = st["T"], st["de"]
        tau = (t - t.min()) / T
        yy = y / de
        p1, p3, lam2 = np.array(st["M1_p"]), np.array(st["M3_p"]), st["M2_lam"]
        # M2 shares A0,A1 with M1 in the share parameterisation
        p2 = np.array([p1[0], p1[1]])

        axt, axr = axes[i, 0], axes[i, 1]
        axt.plot(tau, yy, "o", ms=1.6, mfc="none", mec=C_DATA, mew=0.5, label="record")
        tt = np.linspace(0, 1, 600)
        axt.plot(tt, m1(p1, tt), "--", lw=0.9, color=C_M1, label="M1")
        if s == "Baijiabao":
            axt.plot(tt, m2(p2, tt, lam2), ":", lw=1.0, color=C_M2, label="M2")
        else:
            axt.plot(tt, m1(p1, tt), ":", lw=0.9, color=C_M2, label="M2")
        axt.plot(tt, m3(p3, tt), "-", lw=1.1, color=C_M3, label="M3")
        axt.set_xlim(-0.02, 1.02)
        axt.set_ylabel(r"$\varepsilon/\Delta\varepsilon$")
        axt.text(0.03, 0.92, f"({chr(97 + 2 * i)}) {s}", transform=axt.transAxes,
                 fontsize=7.5, va="top")
        if i == 3:
            axt.set_xlabel(r"$\tau=(t-t_0)/T$")

        r = yy - m3(p3, tau)
        sig = np.sqrt(st["M3_rss"] / len(t))
        axr.axhspan(-1, 1, color="0.88", zorder=0, lw=0)
        axr.axhline(0, color="k", lw=0.5)
        axr.plot(tau, r / sig, "-", lw=0.7, color=C_M3)
        lim = max(3.0, 1.08 * np.max(np.abs(r / sig)))
        axr.set_ylim(-lim, lim)
        axr.set_xlim(-0.02, 1.02)
        axr.set_ylabel(r"$r_{\mathrm{M3}}/\hat\sigma$")
        axr.text(0.03, 0.92, f"({chr(98 + 2 * i)})", transform=axr.transAxes,
                 fontsize=7.5, va="top")
        if i == 3:
            axr.set_xlabel(r"$\tau$")

    handles = [
        Line2D([], [], ls="none", marker="o", mfc="none", mec=C_DATA, mew=0.5, ms=3.2),
        Line2D([], [], ls="--", color=C_M1, lw=0.9),
        Line2D([], [], ls=":", color=C_M2, lw=1.0),
        Line2D([], [], ls="-", color=C_M3, lw=1.1),
    ]
    fig.legend(handles, ["record", "M1", "M2", "M3"], loc="lower center",
               bbox_to_anchor=(0.5, -0.008), ncol=4, frameon=False,
               handlelength=2.0, columnspacing=1.8, fontsize=7.5)
    fig.savefig(os.path.join(OUT, "fig_fits.pdf"), dpi=300)
    fig.savefig(os.path.join(OUT, "fig_fits.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
