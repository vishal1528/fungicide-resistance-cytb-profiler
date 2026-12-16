"""Tests for Phase 3: ProtParam PCA calculations and generated figures."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from tests.conftest import DATA_DIR, PROJECT_ROOT, RESULTS_DIR


def test_run_protparam_pca_properties(ml_mod) -> None:
    meta_df = pd.read_csv(DATA_DIR / "protein_metadata.csv", keep_default_na=False)
    meta_df["is_partial"] = meta_df["is_partial"].astype(str).str.lower() == "true"
    scr_df = pd.read_csv(RESULTS_DIR / "target_site_screening.csv", keep_default_na=False)

    scores_df, loadings_df, variance_df = ml_mod.run_protparam_pca(meta_df, scr_df)
    assert len(scores_df) == 22
    assert list(loadings_df["feature"]) == ml_mod.PROTPARAM_FEATURES
    assert len(variance_df) == 4

    # Variance ratios must sum to 1.0 and be non-increasing
    ratios = variance_df["explained_variance_ratio"].to_numpy()
    assert math.isclose(float(ratios.sum()), 1.0, abs_tol=1e-5)
    assert np.all(np.diff(ratios) <= 1e-9)

    # Loading matrix rows/cols must be orthonormal
    l_mat = loadings_df[["PC1", "PC2", "PC3", "PC4"]].to_numpy()
    assert np.allclose(l_mat.T @ l_mat, np.eye(4), atol=1e-5)


def test_plot_functions_create_valid_pngs(ml_mod, tmp_path) -> None:
    meta_df = pd.read_csv(DATA_DIR / "protein_metadata.csv", keep_default_na=False)
    meta_df["is_partial"] = meta_df["is_partial"].astype(str).str.lower() == "true"
    scr_df = pd.read_csv(RESULTS_DIR / "target_site_screening.csv", keep_default_na=False)

    scores_df, loadings_df, variance_df = ml_mod.run_protparam_pca(meta_df, scr_df)
    fig1 = tmp_path / "target_site_screening.png"
    fig4 = tmp_path / "protparam_pca.png"

    ml_mod.configure_plot_style()
    ml_mod.plot_target_site_screening(scr_df, meta_df, fig1)
    ml_mod.plot_protparam_pca(scores_df, loadings_df, variance_df, fig4)

    for fig_path in (fig1, fig4):
        assert fig_path.exists()
        raw = fig_path.read_bytes()
        assert raw[:8] == b"\x89PNG\r\n\x1a\n"
        assert len(raw) > 20_000


def test_phase3_outputs_exist_and_valid() -> None:
    expected_csvs = [
        RESULTS_DIR / "protparam_pca_scores.csv",
        RESULTS_DIR / "protparam_pca_loadings.csv",
        RESULTS_DIR / "protparam_pca_variance.csv",
    ]
    for path in expected_csvs:
        assert path.exists(), f"Missing PCA output: {path}"

    expected_figs = [
        RESULTS_DIR / "target_site_screening.png",
        RESULTS_DIR / "shannon_entropy_profile.png",
        RESULTS_DIR / "cytb_phylogeny.png",
        RESULTS_DIR / "protparam_pca.png",
    ]
    for fig_path in expected_figs:
        assert fig_path.exists(), f"Missing figure: {fig_path}"
        raw = fig_path.read_bytes()
        assert raw[:8] == b"\x89PNG\r\n\x1a\n"
        assert len(raw) > 20_000


def test_readme_plain_english_no_em_dashes() -> None:
    readme_path = PROJECT_ROOT / "README.md"
    assert readme_path.exists()
    text = readme_path.read_text(encoding="utf-8")
    assert "\u2014" not in text
    assert "\u2013" not in text
    assert "target_site_screening" in text
    assert (PROJECT_ROOT / "run_pipeline.py").exists()
