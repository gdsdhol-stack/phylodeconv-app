# phylodeconv Web App (Streamlit Community Cloud)

Always-free ($0) Streamlit web interface for [`gdsdhol-stack/phylodeconv`](https://github.com/gdsdhol-stack/phylodeconv) (`v0.9.0`).

## Features

- **Stage 1 — Cross-Species Immune Deconvolution:** Estimate circulating immune cell-count fractions across 11 vertebrate species using `DWLS`, primal `NuSVR`, `MuSiC`, or `NNLS`, with automatic whole-blood vs. PBMC gating and cell-size scaling.
- **Stage 2 — Immune Cell-State Overlay (new in v0.9.0):** Overlay 10 ortholog-audited, whole-blood lineage-pure functional state modules (T exhaustion, T activation, T naive/memory, cytotoxicity, B activation/plasma, myeloid M1/M2 polarization, granulocyte activation, interferon ISG, proliferation) directly on top of fixed Stage 1 fractions, with `3%` abundance-floor safety gating and cohort heatmaps.
- **Tier 2 Condition Contrasts:** Optionally upload a `sample,group` table to run composition-adjusted Welch/Mann-Whitney tests paired with 4-parameter HC3 TOAST/CeDAR-style interaction regression (comparing naive bulk vs. per-cell overlay shifts).
- **One-Click Exports:** Download `fractions.csv`, `state_scores.csv`, `state_confidence.csv`, `module_summary.csv`, `state_contrast.csv`, and `summary_stats.csv`.

## Deploy Free on Streamlit Community Cloud

1. Push this repository to `gdsdhol-stack/phylodeconv-app` (branch `main`).
2. Sign in to [share.streamlit.io](https://share.streamlit.io) with GitHub → **Create app** → pick `gdsdhol-stack/phylodeconv-app`, branch `main`, main file `app.py` → **Deploy** (existing deployments auto-redeploy on push to `main`).

> Note: Free Streamlit Community Cloud apps sleep after 12 hours of inactivity and wake when a visitor clicks the wake-up button.
