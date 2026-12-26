"""Free Streamlit Community Cloud web UI for phylodeconv (v0.9.0).

Deploy directly from a public GitHub repository at https://share.streamlit.io
with zero server costs.
"""

from __future__ import annotations

import io
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.patches import Patch
from phylodeconv import (
    DEFAULT_STATE_MODULES,
    SUPPORTED_SPECIES,
    DWLSDeconvolver,
    MuSiCDeconvolver,
    NNLSDeconvolver,
    NuSVRDeconvolver,
    PhyloDeconvolver,
    __version__,
    load_signature,
    load_variance,
    normalize_cpm,
    overlay_cell_states,
)

MAMMAL_REF_PANEL = ["human", "mouse", "swine", "dog", "horse", "cattle"]
ALL_REF_SPECIES = MAMMAL_REF_PANEL + ["chicken"]
VALIDATED_TARGETS = {"human", "dog", "swine", "horse"}

NICE_MODULE_LABELS = {
    "T_exhaustion": "T exhaustion",
    "T_activation": "T activation",
    "T_naive_memory": "T naive / memory",
    "Cytotoxicity": "Cytotoxicity",
    "B_activation_plasma": "B activation / plasma",
    "Myeloid_inflammatory_M1": "Myeloid inflamm. / M1",
    "Myeloid_regulatory_M2": "Myeloid reg. / M2",
    "Granulocyte_activation": "Granulocyte activation",
    "Interferon_ISG": "Interferon / ISG",
    "Proliferation_cell_cycle": "Proliferation / cycle",
}


def _build_solver(solver_name: str):
    if solver_name == "DWLS (default)":
        return DWLSDeconvolver()
    if solver_name == "NuSVR (primal linear)":
        return NuSVRDeconvolver(backend="primal", n_permutations=0)
    if solver_name == "MuSiC":
        return MuSiCDeconvolver()
    return NNLSDeconvolver()


@st.cache_resource(show_spinner=False)
def _load_refs(ref_species: tuple[str, ...], include_var: bool):
    sigs: Dict[str, pd.DataFrame] = {
        sp: load_signature(sp, gene_space="ortholog") for sp in ref_species
    }
    var_by_sp: Dict[str, pd.DataFrame] | None = None
    if include_var:
        loaded: Dict[str, pd.DataFrame] = {}
        for sp in ref_species:
            try:
                loaded[sp] = load_variance(sp, gene_space="ortholog")
            except Exception:
                pass
        var_by_sp = loaded or None
    return sigs, var_by_sp


def _make_synthetic_demo(target_species: str, n_samples: int = 6) -> tuple[pd.DataFrame, pd.Series]:
    """Create a synthetic bulk matrix (signature + state-module genes) and demo groups for UI testing."""
    ref_sp = target_species if target_species in ALL_REF_SPECIES else "human"
    sig = load_signature(ref_sp, gene_space="ortholog").clip(lower=0.0)
    rng = np.random.default_rng(42)
    weights = rng.dirichlet(np.ones(sig.shape[1]) * 2.0, size=n_samples)
    mix = sig.values @ weights.T
    noise = rng.lognormal(mean=0.0, sigma=0.06, size=mix.shape)
    sample_names = [
        f"demo_ctrl_{i + 1}" if i < n_samples // 2 else f"demo_stim_{i - n_samples // 2 + 1}"
        for i in range(n_samples)
    ]
    groups = pd.Series(
        ["Baseline" if i < n_samples // 2 else "Stimulated" for i in range(n_samples)],
        index=sample_names,
        name="group",
    )
    df = pd.DataFrame(mix * noise, index=sig.index, columns=sample_names)

    # Append conserved state-module markers not already in signature so the State Overlay tab previews cleanly
    existing = set(df.index.astype(str).str.upper())
    extra_rows: Dict[str, np.ndarray] = {}
    scale = max(float(np.median(df.sum(axis=0))) / 1e4, 1.0)
    ct_cols = list(sig.columns)

    def _lineage_weight(lineage: str) -> np.ndarray:
        if lineage == "T_cell":
            idx = [j for j, c in enumerate(ct_cols) if c in ("CD4_T", "CD8_T", "gd_T", "T_cell")]
        elif lineage == "Cytotoxic":
            idx = [j for j, c in enumerate(ct_cols) if c in ("CD8_T", "NK", "gd_T")]
        elif lineage == "B_lineage":
            idx = [j for j, c in enumerate(ct_cols) if c in ("B_cell", "Plasma")]
        elif lineage == "Monocyte":
            idx = [j for j, c in enumerate(ct_cols) if c == "Monocyte"]
        elif lineage == "Granulocyte":
            idx = [j for j, c in enumerate(ct_cols) if c == "Granulocyte"]
        elif lineage == "Myeloid":
            idx = [j for j, c in enumerate(ct_cols) if c in ("Monocyte", "DC", "Granulocyte")]
        else:
            return np.ones(n_samples, dtype=np.float64)
        return weights[:, idx].sum(axis=1) if idx else np.full(n_samples, 0.15, dtype=np.float64)

    for mname, mod in DEFAULT_STATE_MODULES.items():
        fw = np.maximum(_lineage_weight(mod.target_lineage), 0.05)
        for g in mod.genes:
            if g.upper() in existing or g in extra_rows:
                continue
            mult = np.ones(n_samples, dtype=np.float64)
            if mname in ("T_activation", "T_exhaustion", "Interferon_ISG"):
                mult[n_samples // 2 :] = 3.0
            elif mname == "T_naive_memory":
                mult[n_samples // 2 :] = 0.5
            g_noise = rng.lognormal(mean=0.0, sigma=0.10, size=n_samples)
            extra_rows[g] = 40.0 * scale * fw * mult * g_noise

    if extra_rows:
        extra_df = pd.DataFrame.from_dict(extra_rows, orient="index", columns=sample_names)
        df = pd.concat([df, extra_df], axis=0)
    return normalize_cpm(df), groups


def _read_matrix(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    raw = uploaded_file.getvalue()
    buf = io.BytesIO(raw)
    sep = "	" if name.endswith((".tsv", ".txt")) else ","
    df = pd.read_csv(buf, sep=sep, index_col=0)
    df = df.apply(pd.to_numeric, errors="coerce").dropna(how="all")
    if df.empty:
        raise ValueError("Uploaded matrix contains no numeric gene expression rows.")
    if df.index.duplicated().any():
        df = df.groupby(df.index).mean()
    return df


def _read_group_table(uploaded_file) -> pd.Series:
    name = uploaded_file.name.lower()
    buf = io.BytesIO(uploaded_file.getvalue())
    sep = "	" if name.endswith((".tsv", ".txt")) else ","
    gdf = pd.read_csv(buf, sep=sep)
    if gdf.shape[1] < 2:
        raise ValueError("Group table must have at least two columns (sample, group).")
    s_col, g_col = gdf.columns[0], gdf.columns[1]
    out = pd.Series(
        gdf[g_col].astype(str).str.strip().values,
        index=gdf[s_col].astype(str).str.strip().values,
        name="group",
    )
    return out[~out.index.duplicated(keep="first")]


def _plot_fractions(fractions: pd.DataFrame) -> plt.Figure:
    n_samples = len(fractions)
    fig_height = max(3.2, min(10.0, 0.55 * n_samples + 1.8))
    fig, ax = plt.subplots(figsize=(8.8, fig_height))
    fractions.plot(kind="barh", stacked=True, ax=ax, colormap="tab20", width=0.72)
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Estimated cell-count fraction")
    ax.set_ylabel("Sample")
    ax.set_title("Estimated circulating immune cell composition")
    ax.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", frameon=False)
    ax.invert_yaxis()
    fig.tight_layout()
    return fig


def _plot_state_heatmap(
    scores: pd.DataFrame,
    z_scores: pd.DataFrame,
    confidence: pd.DataFrame,
) -> plt.Figure:
    """Plot cohort z-scores (n >= 3) or per-cell log2 scores (n < 3), marking low-abundance cells."""
    use_z = scores.shape[0] >= 3 and z_scores.notna().any().any()
    mat = z_scores.copy() if use_z else scores.copy()
    labels = [NICE_MODULE_LABELS.get(c, c) for c in mat.columns]

    n_samples, n_mods = mat.shape
    fig_w = max(8.5, 0.78 * n_mods + 2.4)
    fig_h = max(3.4, min(11.0, 0.48 * n_samples + 2.0))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    vals = mat.to_numpy(dtype=float)
    masked = np.ma.masked_invalid(vals)

    if use_z:
        vmax = float(np.nanmax(np.abs(vals))) if np.isfinite(vals).any() else 2.0
        vmax = max(1.5, min(3.0, vmax))
        cmap = plt.get_cmap("RdBu_r").copy()
        cmap.set_bad(color="#e5e7eb")
        im = ax.imshow(masked, aspect="auto", cmap=cmap, vmin=-vmax, vmax=vmax)
        cbar_label = "Per-cell state z-score (cohort-centered)"
        title = "Composition-adjusted immune cell states (cohort z-scores)"
    else:
        vmin = float(np.nanmin(vals)) if np.isfinite(vals).any() else 0.0
        vmax = float(np.nanmax(vals)) if np.isfinite(vals).any() else 10.0
        cmap = plt.get_cmap("YlGnBu").copy()
        cmap.set_bad(color="#e5e7eb")
        im = ax.imshow(masked, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        cbar_label = "Per-cell state score (log2 CPM / f_mRNA + 1)"
        title = "Composition-adjusted immune cell states (per-cell log2 score)"

    ax.set_xticks(np.arange(n_mods))
    ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=8.8)
    ax.set_yticks(np.arange(n_samples))
    ax.set_yticklabels(list(mat.index), fontsize=8.8)
    ax.set_title(title, fontsize=10.5, fontweight="bold")

    # Annotate low-abundance / insufficient-marker cells subtly
    for i in range(n_samples):
        for j in range(n_mods):
            cf = str(confidence.iloc[i, j])
            if cf != "high":
                ax.text(j, i, "low", ha="center", va="center", fontsize=7.0, color="#4b5563", fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.02)
    cbar.set_label(cbar_label, fontsize=8.8)
    fig.tight_layout()
    return fig


def _plot_contrast_comparison(contrast_df: pd.DataFrame, group_a: str, group_b: str) -> plt.Figure:
    """Plot diverging Naive Bulk vs Overlay Per-Cell log2FC with dual-tier significance annotations."""
    d = contrast_df.copy()
    d["label"] = d["module"].map(lambda x: NICE_MODULE_LABELS.get(x, x))
    d = d.sort_values("delta_log2", ascending=True).reset_index(drop=True)
    y = np.arange(len(d))
    h = 0.36

    fig, ax = plt.subplots(figsize=(8.6, max(4.2, 0.48 * len(d) + 1.5)))
    ax.barh(y - h / 2, d["naive_delta_log2"], height=h, color="#E3B3B0", edgecolor="#A85555", lw=0.75)
    ov_colors = ["#1B9E77" if (pd.notna(v) and v >= 0) else "#2B5C8F" for v in d["delta_log2"]]
    ax.barh(y + h / 2, d["delta_log2"], height=h, color=ov_colors, edgecolor="#1F2937", lw=0.75)
    ax.axvline(0.0, color="#333333", lw=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(d["label"], fontsize=8.8)
    ax.set_xlabel(f"State shift (log2FC, {group_a} vs {group_b})")
    ax.set_title(f"Tier 2 state contrast: {group_a} vs {group_b}", fontsize=10.5, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    all_vals = np.concatenate([
        d["naive_delta_log2"].dropna().to_numpy(dtype=float),
        d["delta_log2"].dropna().to_numpy(dtype=float),
    ])
    if len(all_vals):
        vmin, vmax = float(np.nanmin(all_vals)), float(np.nanmax(all_vals))
        span = max(vmax - vmin, 1.0)
        ax.set_xlim(vmin - 0.22 * span, vmax + 0.28 * span)
        for idx, row in d.iterrows():
            val = row["delta_log2"]
            q = row.get("welch_fdr", np.nan)
            iq = row.get("interaction_fdr", np.nan)
            conc = bool(row.get("concordant_direction", False))
            if pd.isna(val) or pd.isna(q):
                continue
            star = "***" if q < 1e-3 else ("**" if q < 1e-2 else ("*" if q < 0.05 else ""))
            if pd.notna(iq) and iq < 0.05 and conc:
                star = f"{star}†" if star else "†"
            if star:
                offset = 0.03 * span if val >= 0 else -0.03 * span
                ha = "left" if val >= 0 else "right"
                ax.text(val + offset, idx + h / 2, star, va="center", ha=ha, fontsize=8.8, fontweight="bold")

    handles = [
        Patch(facecolor="#1B9E77", edgecolor="#1F2937", lw=0.75, label="Overlay per-cell (up, log2FC)"),
        Patch(facecolor="#2B5C8F", edgecolor="#1F2937", lw=0.75, label="Overlay per-cell (down, log2FC)"),
        Patch(facecolor="#E3B3B0", edgecolor="#A85555", lw=0.75, label="Naive bulk (unadjusted log2FC)"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False, fontsize=8.2)
    fig.tight_layout()
    return fig


def main() -> None:
    st.set_page_config(
        page_title=f"phylodeconv v{__version__} | Gagan's Science Stack",
        layout="wide",
    )

    st.title(f"phylodeconv (v{__version__})")
    st.caption(
        "Cross-species bulk RNA-seq immune cell deconvolution & functional cell-state overlay across 11 vertebrate species. "
        "Part of Gagan's Science Stack · Source: https://github.com/gdsdhol-stack/phylodeconv"
    )

    with st.sidebar:
        st.header("Deconvolution Settings")
        target_options = sorted(SUPPORTED_SPECIES.keys())
        default_idx = target_options.index("dog") if "dog" in target_options else 0
        target_species = st.selectbox("Target species", options=target_options, index=default_idx)

        panel_default = (
            "Chicken only" if target_species == "chicken" else "6-mammal panel (recommended)"
        )
        panel_choice = st.radio(
            "Reference panel",
            options=["6-mammal panel (recommended)", "All 7 vertebrates (incl. chicken)", "Chicken only"],
            index=["6-mammal panel (recommended)", "All 7 vertebrates (incl. chicken)", "Chicken only"].index(panel_default),
        )

        solver_name = st.selectbox(
            "Solver",
            options=["DWLS (default)", "NuSVR (primal linear)", "MuSiC", "NNLS"],
            index=0,
        )

        tissue = st.selectbox(
            "Tissue mode",
            options=["auto", "pbmc", "whole_blood", "tme"],
            index=0,
            help="Use 'pbmc' explicitly for inflamed PBMCs containing low-density granulocytes.",
        )

        already_orth = st.checkbox(
            "Input genes are already human ortholog symbols",
            value=False,
        )

        st.divider()
        st.header("Cell-State Overlay (v0.9.0)")
        enable_states = st.checkbox(
            "Enable functional cell-state overlay",
            value=True,
            help="Overlay 10 ortholog-audited functional immune state programs on top of fixed Stage 1 fractions.",
        )
        min_fraction = st.slider(
            "Abundance floor (min fraction)",
            min_value=0.01,
            max_value=0.10,
            value=0.03,
            step=0.01,
            disabled=not enable_states,
            help="Lineage-restricted state scores are flagged/masked when target cell abundance falls below this floor.",
        )
        mask_low_abundance = st.checkbox(
            "Mask scores below floor (strict mode)",
            value=True,
            disabled=not enable_states,
            help="Sets strict per-cell scores to NaN below the abundance floor while retaining floor-clamped stabilized scores.",
        )

    if target_species not in VALIDATED_TARGETS:
        st.info(
            f"**Validation note:** `{target_species}` is *supported, not independently validated* "
            f"in v{__version__}. Ground-truth / healthy-baseline validation covers human, dog, swine, and horse."
        )

    st.subheader("1. Provide Bulk RNA-seq Expression Matrix")
    st.write(
        "Upload a genes × samples `.tsv`, `.txt`, or `.csv` file (raw counts or TPM; CPM-normalized automatically), "
        "or run a quick synthetic demo."
    )

    uploaded = st.file_uploader(
        "Bulk RNA-seq matrix (.tsv, .txt, .csv)",
        type=["tsv", "txt", "csv"],
    )

    with st.expander("Optional: Upload Sample Groups for Tier 2 Condition Comparison (Case vs Control)"):
        st.write("Upload a two-column `.csv` or `.tsv` file (`sample,group`) to run composition-adjusted Welch/Mann-Whitney + TOAST/CeDAR interaction tests.")
        uploaded_groups = st.file_uploader(
            "Sample groups table (.csv, .tsv)",
            type=["csv", "tsv", "txt"],
            key="group_uploader",
        )

    col_run, col_demo = st.columns([1, 1])
    run_upload = col_run.button(
        "Run Deconvolution",
        type="primary",
        disabled=uploaded is None,
        use_container_width=True,
    )
    run_demo = col_demo.button("Run Synthetic Demo (UI Test)", use_container_width=True)

    if run_upload or run_demo:
        try:
            if run_demo:
                bulk_cpm, demo_groups = _make_synthetic_demo(target_species)
                use_orth = True
                group_series: Optional[pd.Series] = demo_groups
                is_demo = True
            else:
                raw_df = _read_matrix(uploaded)
                bulk_cpm = normalize_cpm(raw_df)
                use_orth = already_orth
                group_series = _read_group_table(uploaded_groups) if uploaded_groups is not None else None
                is_demo = False
        except Exception as exc:
            st.error(f"Could not read input data: {exc}")
            st.stop()

        if panel_choice == "6-mammal panel (recommended)":
            ref_species: List[str] = MAMMAL_REF_PANEL
        elif panel_choice == "Chicken only":
            ref_species = ["chicken"]
        else:
            ref_species = ALL_REF_SPECIES

        chicken_warn = target_species != "chicken" and "chicken" in ref_species

        with st.spinner("Loading references, running deconvolution, and computing cell-state overlay…"):
            try:
                sigs, var_by_sp = _load_refs(tuple(ref_species), include_var=(solver_name == "MuSiC"))
                phylo = PhyloDeconvolver(
                    sigs,
                    deconvolver=_build_solver(solver_name),
                    batch_mode="auto",
                    signature_spike_cap_q="auto_cross_species",
                    cross_subject_var_by_species=var_by_sp,
                )
                res = phylo.deconvolve(
                    bulk_cpm,
                    target_species=target_species,
                    tissue=tissue,
                    already_human_orthologs=use_orth,
                )
                state_res = None
                if enable_states:
                    state_res = overlay_cell_states(
                        res,
                        bulk_cpm,
                        target_species=target_species,
                        already_human_orthologs=use_orth,
                        min_fraction=float(min_fraction),
                        mask_low_abundance=bool(mask_low_abundance),
                    )
            except Exception as exc:
                st.error(f"Analysis failed: {exc}")
                st.stop()

        st.session_state["last_run"] = {
            "res": res,
            "state_res": state_res,
            "bulk_cpm": bulk_cpm,
            "target_species": target_species,
            "use_orth": use_orth,
            "min_fraction": float(min_fraction),
            "mask_low_abundance": bool(mask_low_abundance),
            "group_series": group_series,
            "is_demo": is_demo,
            "chicken_warn": chicken_warn,
        }

    run_data = st.session_state.get("last_run")
    if not run_data:
        st.stop()

    res = run_data["res"]
    state_res = run_data["state_res"]
    bulk_cpm = run_data["bulk_cpm"]
    run_species = run_data["target_species"]
    run_orth = run_data["use_orth"]
    run_min_frac = run_data["min_fraction"]
    run_mask = run_data["mask_low_abundance"]
    group_series = run_data["group_series"]

    if run_data["is_demo"]:
        st.warning(
            "Showing results from a **synthetic matrix generated from the built-in signature + state markers** "
            "strictly to preview the interface—not a biological benchmark."
        )
    if run_data["chicken_warn"]:
        st.warning(
            "Including `chicken` for a mammalian target is discouraged—nucleated `Thrombocyte` "
            "signatures can absorb platelet transcripts in mammalian PBMCs."
        )

    tab_frac, tab_states, tab_diag = st.tabs([
        "Cell Fractions",
        "Cell-State Overlay (v0.9.0)",
        "Fit Diagnostics & Weights",
    ])

    with tab_frac:
        st.subheader("Estimated Cell-Count Fractions")
        st.dataframe(res.fractions.round(4), use_container_width=True)

        fig = _plot_fractions(res.fractions)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        st.download_button(
            "Download fractions.csv",
            data=res.fractions.to_csv(),
            file_name=f"phylodeconv_{run_species}_fractions.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with tab_states:
        if state_res is None:
            st.info("Cell-State Overlay was disabled for this run. Enable it in the sidebar and click **Run Deconvolution**.")
        else:
            st.subheader("Composition-Adjusted Functional Immune Cell States")
            st.caption(
                f"Computed directly on top of fixed Stage 1 raw mRNA fractions across 10 ortholog-audited, "
                f"whole-blood lineage-pure modules (`min_fraction = {run_min_frac:.0%}`). "
                f"Cells labeled `low` fall below the abundance floor and are masked in strict scores."
            )

            fig_hm = _plot_state_heatmap(state_res.scores, state_res.z_scores, state_res.confidence)
            st.pyplot(fig_hm, use_container_width=True)
            plt.close(fig_hm)

            view_mode = st.radio(
                "Inspect table",
                options=[
                    "Strict per-cell scores (log2 CPM/f_mRNA + 1)",
                    "Stabilized scores (floor-clamped)",
                    "Cohort z-scores",
                    "Confidence flags",
                    "Module coverage summary",
                ],
                horizontal=True,
            )
            if view_mode.startswith("Strict"):
                st.dataframe(state_res.scores.round(3), use_container_width=True)
            elif view_mode.startswith("Stabilized"):
                st.dataframe(state_res.scores_stabilized.round(3), use_container_width=True)
            elif view_mode.startswith("Cohort"):
                if state_res.z_scores.notna().any().any():
                    st.dataframe(state_res.z_scores.round(3), use_container_width=True)
                else:
                    st.info("Cohort z-scores require at least 3 samples.")
            elif view_mode.startswith("Confidence"):
                st.dataframe(state_res.confidence, use_container_width=True)
            else:
                st.dataframe(state_res.module_summary, use_container_width=True)

            s_dl1, s_dl2, s_dl3 = st.columns(3)
            s_dl1.download_button(
                "Download state_scores.csv",
                data=state_res.scores.to_csv(),
                file_name=f"phylodeconv_{run_species}_state_scores.csv",
                mime="text/csv",
                use_container_width=True,
            )
            s_dl2.download_button(
                "Download state_confidence.csv",
                data=state_res.confidence.to_csv(),
                file_name=f"phylodeconv_{run_species}_state_confidence.csv",
                mime="text/csv",
                use_container_width=True,
            )
            s_dl3.download_button(
                "Download module_summary.csv",
                data=state_res.module_summary.to_csv(index=False),
                file_name=f"phylodeconv_{run_species}_state_module_summary.csv",
                mime="text/csv",
                use_container_width=True,
            )

            # Tier 2 Condition Contrast (when sample groups with >=2 eligible groups are provided)
            if group_series is not None:
                aligned = group_series.reindex(res.fractions.index).dropna()
                counts = aligned.value_counts()
                eligible = sorted(counts[counts >= 2].index.tolist())
                if len(eligible) >= 2:
                    st.divider()
                    st.subheader("Tier 2 Condition Contrast (Case vs Control)")
                    c1, c2 = st.columns(2)
                    case_grp = c1.selectbox("Case group", options=eligible, index=len(eligible) - 1)
                    ctrl_options = [g for g in eligible if g != case_grp]
                    ctrl_grp = c2.selectbox("Control group", options=ctrl_options, index=0)

                    contrast_res = overlay_cell_states(
                        res,
                        bulk_cpm,
                        target_species=run_species,
                        already_human_orthologs=run_orth,
                        min_fraction=run_min_frac,
                        mask_low_abundance=run_mask,
                        group_labels=aligned,
                        contrast=(case_grp, ctrl_grp),
                    )
                    cdf = contrast_res.contrast_results
                    if cdf is not None and not cdf.empty:
                        fig_c = _plot_contrast_comparison(cdf, case_grp, ctrl_grp)
                        st.pyplot(fig_c, use_container_width=True)
                        plt.close(fig_c)

                        st.caption(
                            "Significance marks on overlay bars: Tier 1 Welch BH-FDR (`* <0.05`, `** <0.01`, `*** <0.001`); "
                            "`†` denotes dual-tier confirmation with directionally concordant Tier 2 TOAST/CeDAR interaction FDR < 0.05."
                        )
                        st.dataframe(cdf, use_container_width=True)
                        st.download_button(
                            "Download state_contrast.csv",
                            data=cdf.to_csv(index=False),
                            file_name=f"phylodeconv_{run_species}_state_contrast_{case_grp}_vs_{ctrl_grp}.csv",
                            mime="text/csv",
                            use_container_width=True,
                        )
                else:
                    st.info("Uploaded group table needs at least two groups with ≥ 2 overlapping samples each to run Tier 2 contrasts.")

    with tab_diag:
        if res.summary_stats is not None:
            st.subheader("Fit Diagnostics (`summary_stats`)")
            st.dataframe(res.summary_stats, use_container_width=True)
            st.download_button(
                "Download summary_stats.csv",
                data=res.summary_stats.to_csv(),
                file_name=f"phylodeconv_{run_species}_summary_stats.csv",
                mime="text/csv",
                use_container_width=True,
            )

        if res.species_weights:
            st.subheader("Reference Species Phylogenetic Weights")
            st.json({k: round(float(v), 4) for k, v in res.species_weights.items()})


if __name__ == "__main__":
    main()
