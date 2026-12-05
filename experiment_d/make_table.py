# -*- coding: utf-8 -*-
"""Build Table 6 (tab_synthetic.tex) from synthetic_summary.csv and syn_shape_achoma.csv."""
import os
import pandas as pd
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("SYN_OUT", os.path.join(HERE, "results"))
s = pd.read_csv(os.path.join(OUT, "synthetic_summary.csv"))
h = pd.read_csv(os.path.join(OUT, "syn_shape_achoma.csv"))

order = [("Control", "white"), ("Gilman", "white"), ("Gradenbach", "white"),
         ("Gradenbach", "block"), ("Achoma", "white"),
         ("Baijiabao", "white"), ("Baijiabao", "block")]
name = {"Control": "Uniform grid", "Gilman": "Gilman", "Gradenbach": "Gradenbach",
        "Achoma": "Achoma", "Baijiabao": "Baijiabao"}
mode = {"white": "white", "block": "block"}

rows = []
for site, md in order:
    sub = s[(s.site == site) & (s["mode"] == md)].sort_values("alpha_true")
    for k, (_, r) in enumerate(sub.iterrows()):
        lab = rf"\multirow{{3}}{{*}}{{{name[site]}}}" if k == 0 else ""
        nlab = rf"\multirow{{3}}{{*}}{{{int(r.n)}}}" if k == 0 else ""
        rows.append(
            f"{lab} & {mode[md]} & {nlab} & {r.alpha_true:.1f} & {r['median']:.2f} & "
            f"{r.q10:.2f}--{r.q90:.2f} & {r.ci_width:.2f} & {r.coverage:.2f} \\\\")
    rows.append(r"\addlinespace[2pt]")

rows.append(r"\midrule")
rows.append(r"\multicolumn{8}{l}{\emph{Same 45 epochs, Achoma's own split of the rise "
            r"($A_1=0.34$, $A_2=0.58$, $\lambda\to0$)}}\\")
rows.append(r"\addlinespace[2pt]")
for k, (a, sub) in enumerate(h.groupby("alpha_true")):
    lab = r"\multirow{3}{*}{\emph{Achoma, tail-heavy}}" if k == 0 else ""
    nlab = r"\multirow{3}{*}{45}" if k == 0 else ""
    med = sub.alpha_hat.median()
    q10, q90 = sub.alpha_hat.quantile(.1), sub.alpha_hat.quantile(.9)
    rows.append(f"{lab} & white & {nlab} & {a:.1f} & {med:.2f} & {q10:.2f}--{q90:.2f} & "
                f"{sub.width.median():.2f} & {sub.covers.mean():.2f} \\\\")

body = "\n".join(rows)
tex = r"""\begin{table}[!htbp]
\caption{Recovery of a known order on synthetic series built on the sampling
grids, noise scales and error structures of the four records. All rows except the
last block share one truth, Eq.~\eqref{eq:truth}, with $A_1=0.6$, $A_2=0.4$,
$\lambda=2$, so that only the design differs between rows. The order column gives
$\alpha^*$; the next two columns give the median and the 10th--90th percentile
range of $\hat\alpha$ over 60 replicates, followed by the median width of the
95 per cent profile interval and the fraction of replicates in which that interval
contains $\alpha^*$. \emph{White} uses independent Gaussian errors at the
residual scale of that record, \emph{block} a moving block resample of the
record's own residuals with the block length of Section~\ref{sec:dependence};
marginal variances are identical. The last block repeats the Achoma grid with the
amplitude split of the Achoma fit itself.}
\label{tab:synthetic}
\small
\begin{tabular}{@{}llrrrrrr@{}}
\toprule
Design & errors & $n$ & $\alpha^*$ & median $\hat\alpha$ & 10--90\% & width & coverage \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open(os.path.join(OUT, "tab_synthetic.tex"), "w", encoding="utf-8").write(tex)
print(tex)
