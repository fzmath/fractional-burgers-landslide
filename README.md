# Fractional Burgers creep inversion pipeline for landslide displacement time series (code and datasets)

**Code accompanying Wang & Jin (2026), two companion manuscripts:**

1. *Bound and scale dependence in the inversion of fractional-order creep models for landslide records* — methods paper, prepared for **Engineering Geology**.
2. *Applicability boundary of the fractional Burgers model for landslide failure early warning* — **Natural Hazards and Earth System Sciences** (in review; application paper).

This repository hosts the shared pipeline and the four controlled numerical experiments that establish **when** the fractional-order Burgers model is (and is not) trustworthy for landslide creep analysis and failure-time estimation. The observational records are summarized below; the Shuping record is NCDC-restricted and its reservoir analysis is reported in the companion application paper, so its scripts and data are not bundled in this release.

- **Gilman Glacier** (Alaska, USA) — near-linear creep, `n = 62`
- **Achoma** (Colca valley, Peru) — accelerating creep to failure on 2020-06-18, `n = 45`
- **Gradenbach** (Austria) — long accelerating-creep record with episodic accelerations, `n = 6746`
- **Baijiabao** (Three Gorges Reservoir, China) — creep modulated by reservoir-level seasonality; processed only after NCDC access
- **Shuping** (Three Gorges Reservoir, China) — reservoir-driven reactivation; restricted data, covered in the companion application paper, not bundled here

The experiments address the four questions reviewers most often raise for this type of study:

| # | Experiment | Question answered |
|---|---|---|
| A | Synthetic-data applicability boundary | Does the advantage of the fractional model grow with creep nonlinearity, or is it an artifact of sampling/noise/length? |
| B | Achoma rolling-origin forecasts | Is the near-perfect retrospective failure-time estimate a real warning capability, or an artifact of selecting the window after the fact? |
| C | Parameter identifiability | Are the fitted fractional order and viscosity distinguishable from simpler alternatives, and are they stable against parameter bounds? |
| D | Recovery of a known order | Given a truth with a known order, what does each design — grid, noise scale, error structure — actually permit the inversion to recover? |

## Repository layout

```
fractional-burgers-landslide/
├── experiment_a/        # synthetic-data boundary experiment (Exp. A)
│   └── code/
│       ├── run_experiment.py        # main: 135-cell full-factorial grid, 10k+ fits
│       ├── postprocess.py           # aggregation → results_all_cells.csv + fig1-4
│       ├── params.json              # grid configuration
│       └── model_selection_source.py# read-only reference of the M1/M2/M3 framework
├── experiment_b/        # Achoma rolling-origin failure-time forecast (Exp. B)
│   ├── experiment_b_rolling.py      # main: rolling forecasts, Fukuzono vs inverse-velocity
│   └── make_plots.py                # error-vs-lead, representative fits
├── experiment_c/        # parameter identifiability (Exp. C)
│   ├── common.py                    # M3 inversion, profile likelihood, AIC/BIC, correlation
│   ├── step0_reproduce_bench.py     # reproduce four-case optimum + timing benchmark
│   ├── step1_profile.py             # profile likelihood + 95% CI per case
│   ├── step1b_fine_gradenbach.py    # fine profile near the Gradenbach basin
│   ├── step2_achoma_upper.py        # alpha upper-bound relaxation 5→8→10
│   └── step3_recovery.py            # parameter-recovery simulation (NREP=50)
├── experiment_d/        # recovery of a known order (Exp. D)
│   ├── synthetic_recovery.py        # shared synthetic truth, four designs + control, white/block errors
│   ├── syn_shape_achoma.py          # tail-heavy block on the Achoma grid
│   ├── make_table.py                # → tab_synthetic.tex (Table 6 of the methods paper)
│   ├── fits_share.json              # M3 coefficients of the four records
│   └── results/                     # per-replicate and per-cell outputs behind Table 6
├── manuscript/          # tables and figures of the methods paper
│   ├── audit_tables.py              # → Tables 2, 3 (ΔAIC under four conventions)
│   ├── audit_cap_trunc.py           # → Tables 4, 5 (order cap, truncation)
│   ├── make_fig_profile.py          # → Fig. 2
│   ├── make_figs.py                 # → Figs. 1, 3
│   ├── make_fig_aic.py              # → Fig. 4
│   └── tables/                      # fits_share.json, profile, and the archived table CSVs
├── preprocessing/       # (optional) rebuild clean time series from raw data
│   ├── gilman_preprocess.py         # USGS InSAR → t, strain
│   └── achoma_preprocess.py         # PlanetScope offset-tracking GeoTIFF → t, strain
├── data/                # see data/README.md (data NOT bundled here)
├── requirements.txt
└── LICENSE              # CC BY 4.0 (code and original outputs)
```

## Requirements

Python 3.10+ with `numpy`, `scipy`, `pandas`, `matplotlib`:

```bash
pip install -r requirements.txt
```

Optional (only for rebuilding raw data): `pyshp` (Gilman), `rasterio` (Achoma).

## Data

Three of the four pipeline time series **are already included** under `data/` (Gilman — USGS public domain; Achoma — Zenodo CC BY 4.0; Gradenbach — Zenodo CC BY 4.0), so **Experiments B, C and D run out of the box for these cases**. The **Baijiabao** series is excluded because it is covered by an NCDC data-use agreement that prohibits redistribution — request it via the NCDC portal (DOI 10.12072/ncdc.sanxia.db6815.2025) and place it at `data/Baijiabao/timeseries_clean.csv`. The **Shuping** record (NCDC DOI 10.12072/ncdc.sanxia.db7407.2026) is restricted and belongs to the companion paper; it is neither bundled nor processed by this release.

- Per-dataset sources, DOIs, licenses and file layout: **[data/README.md](data/README.md)**.
- Until the Baijiabao file is available, run the Experiment C scripts with `--skip Baijiabao`:

```bash
cd experiment_c
python step0_reproduce_bench.py --skip Baijiabao
python step1_profile.py         --skip Baijiabao
python step3_recovery.py        --skip Baijiabao
```

To point the scripts at a custom data location:

```bash
export CREEP_DATA_ROOT=/path/to/your/data      # Linux/macOS
$env:CREEP_DATA_ROOT = "D:\your\data"          # Windows PowerShell
```

## Reproducing the experiments

### Experiment A — synthetic-data boundary (~2 h, 10 parallel workers)

```bash
cd experiment_a/code
python run_experiment.py     # 135 cells × 30–100 reps ≈ 10,350 fits → out/raw_results.csv
python postprocess.py        # → out/results_all_cells.csv + fig1_families/fig2_accuracy/fig3_alpha_bias/fig4_misjudge.png
```

Key result: the fractional model's advantage grows with creep nonlinearity; on truly linear data the 5-parameter M3 is selected only 4.0 % (AIC) / 0.3 % (BIC) of the time, and the acceleration–relaxation family shows a corner where M3 wins while `alpha` pins to the upper bound — the signal of external-driver misjudgment.

### Experiment B — Achoma rolling forecasts (seconds)

```bash
cd experiment_b
python experiment_b_rolling.py    # → results_table.csv, summary_by_cut.csv
python make_plots.py              # → fig1/fig2/fig3
```

Key result: with strictly causal truncation only the two latest cut points (88/89 d, i.e. 3–4 d lead) give usable estimates (bias −3.5/−2.5 d); the retrospective full-data fit (t_f ≈ 91.2 d vs true 92.0 d) is reported as retrospective, not as operational warning validation.

### Experiment C — identifiability (minutes)

```bash
cd experiment_c
python step0_reproduce_bench.py       # reproduce_bench.csv
python step1_profile.py               # profile_ci_summary.csv, corr_matrix.csv, boundary_hits.csv, fig
python step1b_fine_gradenbach.py      # fine profile near basin
python step2_achoma_upper.py          # achoma_upper_relax.csv (alpha bound 5→8→10)
python step3_recovery.py              # recovery_summary.csv, recovery_detail.csv, fig
```

Key results: `alpha = 1` is **not** statistically excluded for Gilman (profile-likelihood CI [0.40, 1.50]); Achoma's `alpha ≈ 4.46` is far above 1 and stable when the upper bound is raised 5→8→10 (interior solution); strong `corr(alpha, eta_a)` ridges (up to +1.000) expose weak joint identifiability in long records.

### Experiment D — recovery of a known order (~25 min)

```bash
cd ..
python experiment_d/synthetic_recovery.py     # results/synthetic_recovery.csv + synthetic_summary.csv
python experiment_d/syn_shape_achoma.py       # results/syn_shape_achoma.csv
python experiment_d/make_table.py             # results/tab_synthetic.tex
```

One truth, \(y(\tau)=0.6(1-e^{-2\tau})/(1-e^{-2})+0.4\tau^{\alpha^*}\), is inverted under the sampling grid, noise scale and error structure of each record, so that only the design differs between rows. See `experiment_d/README.md` for the design table and the inversion protocol.

Key results: on a uniform 4000-epoch control the order is recovered at 1.22 / 2.50 / 4.50 with nominal coverage in 60 / 56 / 58 of 60 replicates, so the estimator is sound; 62 epochs (Gilman) leave it unidentifiable under white noise (interval spans the box, width 9.95); 6746 epochs (Gradenbach) give widths 5.03 / 1.21 / 0.51 with coverage 0.97–0.98, but the same grid with block-resampled errors of identical marginal variance collapses coverage to 0.45 / 0.10 / 0.07 while the median estimate stays near the truth — the uncertainty statement, not the point estimate, is what fails; 45 epochs (Achoma) need the record's own tail-heavy amplitude split to narrow the interval from 6.96 to 3.01.

### Manuscript tables and figures (~2 min)

```bash
cd manuscript
python audit_tables.py        # → Tables 2, 3
python audit_cap_trunc.py     # → Tables 4, 5
python make_fig_profile.py    # → Fig. 2
python make_figs.py           # → Figs. 1, 3
python make_fig_aic.py        # → Fig. 4
```

All statistics are computed from the single set of fits in `manuscript/tables/fits_share.json`, in the dimensionless amplitude share of the rise with one box for every record. Tables 2–5 reproduce byte-identically from the bundled data, and Figs. 1, 3 and 4 pixel-identically; see `manuscript/README.md`.

## Citation

```bibtex
@software{wang2026fractional,
  title  = {Fractional Burgers creep inversion pipeline for landslide displacement
            time series (code and datasets)},
  author = {Wang, Fuchang and Jin, Zhitong},
  year   = {2026},
  url    = {https://doi.org/10.5281/zenodo.23272102},
  note   = {Concept DOI covering all versions, always resolves to the latest release.
            Code accompanying two companion manuscripts: a methods paper (prepared
            for Mathematical Geosciences) and an application paper (in review,
            Natural Hazards and Earth System Sciences)}
}
```

## License

- **Code and original processed outputs**: CC BY 4.0 (see [LICENSE](LICENSE)).
- **Data**: third-party licenses as described in [data/README.md](data/README.md) — do not redistribute the NCDC datasets (Baijiabao/Shuping) without permission.

## Funding

Hebei Provincial Natural Science Foundation of China (grant D2025512035).
