"""Free Streamlit Community Cloud web UI for phylodeconv (v0.8.0).

Deploy directly from a public GitHub repository at https://share.streamlit.io
with zero server costs.
"""

from __future__ import annotations

import io
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from phylodeconv import (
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
)

MAMMAL_REF_PANEL = ["human", "mouse", "swine", "dog", "horse", "cattle"]
ALL_REF_SPECIES = MAMMAL_REF_PANEL + ["chicken"]
VALIDATED_TARGETS = {"human", "dog", "swine", "horse"}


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


def _make_synthetic_demo(target_species: str, n_samples: int = 4) -> pd.DataFrame:
    """Create a small synthetic bulk matrix from the reference signature for UI testing."""
    ref_sp = target_species if target_species in ALL_REF_SPECIES else "human"
    sig = load_signature(ref_sp, gene_space="ortholog").clip(lower=0.0)
    rng = np.random.default_rng(42)
    weights = rng.dirichlet(np.ones(sig.shape[1]) * 1.6, size=n_samples)
    mix = sig.values @ weights.T
    noise = rng.lognormal(mean=0.0, sigma=0.08, size=mix.shape)
    df = pd.DataFrame(
        mix * noise,
        index=sig.index,
        columns=[f"demo_sample_{i + 1}" for i in range(n_samples)],
    )
    return normalize_cpm(df)


def _read_matrix(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    raw = uploaded_file.getvalue()
    buf = io.BytesIO(raw)
    sep = "\t" if name.endswith((".tsv", ".txt")) else ","
    df = pd.read_csv(buf, sep=sep, index_col=0)
    df = df.apply(pd.to_numeric, errors="coerce").dropna(how="all")
    if df.empty:
        raise ValueError("Uploaded matrix contains no numeric gene expression rows.")
    if df.index.duplicated().any():
        df = df.groupby(df.index).mean()
    return df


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


def main() -> None:
    st.set_page_config(
        page_title=f"phylodeconv v{__version__} | Gagan's Science Stack",
        layout="wide",
    )

    st.title(f"phylodeconv (v{__version__})")
    st.caption(
        "Cross-species bulk RNA-seq immune cell deconvolution across 11 vertebrate species. "
        "Part of Gagan's Science Stack · Source: https://github.com/gdsdhol-stack/phylodeconv"
    )

    with st.sidebar:
        st.header("Analysis Settings")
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

    if target_species not in VALIDATED_TARGETS:
        st.info(
            f"**Validation note:** `{target_species}` is *supported, not independently validated* "
            f"in v{__version__}. Ground-truth / healthy-baseline validation covers human, dog, swine, and horse."
        )

    st.subheader("1. Provide Bulk RNA-seq Expression Matrix")
    st.write("Upload a genes × samples `.tsv`, `.txt`, or `.csv` file (raw counts or TPM; CPM-normalized automatically), or run a quick synthetic demo.")

    uploaded = st.file_uploader(
        "Bulk RNA-seq matrix (.tsv, .txt, .csv)",
        type=["tsv", "txt", "csv"],
    )

    col_run, col_demo = st.columns([1, 1])
    run_upload = col_run.button("Run Deconvolution", type="primary", disabled=uploaded is None, use_container_width=True)
    run_demo = col_demo.button("Run Synthetic Demo (UI Test)", use_container_width=True)

    if not run_upload and not run_demo:
        st.stop()

    try:
        if run_demo:
            bulk_cpm = _make_synthetic_demo(target_species)
            use_orth = True
            st.warning(
                "Running on a **synthetic matrix generated from the built-in signature** strictly "
                "to preview the interface—not a biological benchmark."
            )
        else:
            raw_df = _read_matrix(uploaded)
            bulk_cpm = normalize_cpm(raw_df)
            use_orth = already_orth
    except Exception as exc:
        st.error(f"Could not read input matrix: {exc}")
        st.stop()

    if panel_choice == "6-mammal panel (recommended)":
        ref_species: List[str] = MAMMAL_REF_PANEL
    elif panel_choice == "Chicken only":
        ref_species = ["chicken"]
    else:
        ref_species = ALL_REF_SPECIES

    if target_species != "chicken" and "chicken" in ref_species:
        st.warning(
            "Including `chicken` for a mammalian target is discouraged—nucleated `Thrombocyte` "
            "signatures can absorb platelet transcripts in mammalian PBMCs."
        )

    with st.spinner("Loading references and running deconvolution…"):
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
        except Exception as exc:
            st.error(f"Deconvolution failed: {exc}")
            st.stop()

    st.subheader("2. Estimated Cell-Count Fractions")
    st.dataframe(res.fractions.round(4), use_container_width=True)

    fig = _plot_fractions(res.fractions)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    dl1, dl2 = st.columns(2)
    dl1.download_button(
        "Download fractions.csv",
        data=res.fractions.to_csv(),
        file_name=f"phylodeconv_{target_species}_fractions.csv",
        mime="text/csv",
        use_container_width=True,
    )

    if res.summary_stats is not None:
        st.subheader("3. Fit Diagnostics (`summary_stats`)")
        st.dataframe(res.summary_stats, use_container_width=True)
        dl2.download_button(
            "Download summary_stats.csv",
            data=res.summary_stats.to_csv(),
            file_name=f"phylodeconv_{target_species}_summary_stats.csv",
            mime="text/csv",
            use_container_width=True,
        )

    if res.species_weights:
        with st.expander("Reference species phylogenetic weights"):
            st.json({k: round(float(v), 4) for k, v in res.species_weights.items()})


if __name__ == "__main__":
    main()
