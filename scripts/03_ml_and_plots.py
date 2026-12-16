"""Phase 3: PCA on ProtParam physicochemical descriptors and publication figures.

Author: Vishal Prasad (B.Sc. Life Sciences, Dyal Singh College, University of Delhi)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from Bio import AlignIO, Phylo
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

METADATA_CSV = DATA_DIR / "protein_metadata.csv"
ALIGNED_FASTA = RESULTS_DIR / "aligned_cytb.fasta"
REF_MAP_CSV = RESULTS_DIR / "reference_position_map.csv"
SCREENING_CSV = RESULTS_DIR / "target_site_screening.csv"
ENTROPY_CSV = RESULTS_DIR / "site_entropy.csv"
TREE_NWK = RESULTS_DIR / "cytb_phylogeny.nwk"

PCA_SCORES_CSV = RESULTS_DIR / "protparam_pca_scores.csv"
PCA_LOADINGS_CSV = RESULTS_DIR / "protparam_pca_loadings.csv"
PCA_VARIANCE_CSV = RESULTS_DIR / "protparam_pca_variance.csv"

FIG_TARGET_SITE_SCREENING = RESULTS_DIR / "target_site_screening.png"
FIG_ENTROPY = RESULTS_DIR / "shannon_entropy_profile.png"
FIG_PHYLOGENY = RESULTS_DIR / "cytb_phylogeny.png"
FIG_PCA = RESULTS_DIR / "protparam_pca.png"

# Length-independent ProtParam descriptors from Biopython ProteinAnalysis
PROTPARAM_FEATURES = ["pI", "GRAVY", "aromaticity", "instability_index"]

SPECIES_ORDER = [
    "Magnaporthe oryzae",
    "Zymoseptoria tritici",
    "Fusarium graminearum",
    "Puccinia triticina",
]

SPECIES_COLORS = {
    "Magnaporthe oryzae": "#D55E00",
    "Zymoseptoria tritici": "#0072B2",
    "Fusarium graminearum": "#009E73",
    "Puccinia triticina": "#7A5195",
}

SPECIES_SHORT = {
    "Magnaporthe oryzae": "M. oryzae",
    "Zymoseptoria tritici": "Z. tritici",
    "Fusarium graminearum": "F. graminearum",
    "Puccinia triticina": "P. triticina (Outgroup)",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def configure_plot_style() -> None:
    """Apply clean, consistent publication aesthetics across all figures."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.8,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def run_protparam_pca(
    meta_df: pd.DataFrame,
    screening_df: pd.DataFrame,
    features: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run standardized PCA on ProtParam physicochemical descriptors."""
    feat_cols = list(features or PROTPARAM_FEATURES)
    merged = meta_df.merge(
        screening_df[["accession", "classification", "res_129", "res_137", "res_143"]],
        on="accession",
        how="left",
    )

    x_raw = merged[feat_cols].astype(float).to_numpy()
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_raw)

    n_components = min(len(feat_cols), len(merged))
    pca = PCA(n_components=n_components, random_state=42)
    scores = pca.fit_transform(x_scaled)
    loadings = pca.components_.copy()  # shape (n_components, n_features)

    # Deterministic sign convention: largest-magnitude loading per PC is positive
    for idx in range(n_components):
        max_col = int(np.argmax(np.abs(loadings[idx])))
        if loadings[idx, max_col] < 0:
            loadings[idx] *= -1.0
            scores[:, idx] *= -1.0

    pc_names = [f"PC{i + 1}" for i in range(n_components)]
    scores_df = merged[
        [
            "accession",
            "species",
            "isolate_or_strain",
            "length_aa",
            "mol_weight",
            "is_partial",
            "classification",
            *feat_cols,
        ]
    ].copy()
    for i, pc in enumerate(pc_names):
        scores_df[pc] = np.round(scores[:, i], 6)

    loadings_df = pd.DataFrame({"feature": feat_cols})
    for i, pc in enumerate(pc_names):
        loadings_df[pc] = np.round(loadings[i, :], 6)

    cum_var = np.cumsum(pca.explained_variance_ratio_)
    variance_df = pd.DataFrame(
        {
            "component": pc_names,
            "explained_variance_ratio": np.round(pca.explained_variance_ratio_, 6),
            "cumulative_variance_ratio": np.round(cum_var, 6),
            "singular_value": np.round(pca.singular_values_, 6),
        }
    )

    return scores_df, loadings_df, variance_df


def plot_target_site_screening(
    screening_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 1: Target-site Qo residue screening matrix across fungal CYTB isolates."""
    df = screening_df.merge(
        meta_df[["accession", "length_aa", "is_partial"]],
        on="accession",
        how="left",
    ).copy()
    df["species_rank"] = df["species"].map({sp: i for i, sp in enumerate(SPECIES_ORDER)})
    df["is_variant"] = ~df["classification"].isin(["Wild-type", "Gap/Not covered"])
    df = df.sort_values(
        by=["species_rank", "is_variant", "is_partial", "accession"],
        ascending=[True, False, True, True],
    ).reset_index(drop=True)

    n_rows = len(df)
    fig, ax = plt.subplots(figsize=(11.8, max(7.0, 0.35 * n_rows + 1.9)))

    sites = [
        ("res_129", "site_129_status", "Pos 129\nWT: F (F129L)"),
        ("res_137", "site_137_status", "Pos 137\nWT: G (G137R)"),
        ("res_143", "site_143_status", "Pos 143\nWT: G (G143A/S)"),
    ]
    col_xs = [0.0, 1.25, 2.50]

    status_colors = {
        "wt": "#DFF2EA",
        "wt_edge": "#65B891",
        "wt_text": "#0E5A3E",
        "var": "#FDE2E1",
        "var_edge": "#C92A2A",
        "var_text": "#8C1111",
        "gap": "#ECEFF1",
        "gap_edge": "#90A4AE",
        "gap_text": "#455A64",
    }

    for row_idx, row in df.iterrows():
        y = n_rows - 1 - row_idx

        # Species strip on the left
        sp_color = SPECIES_COLORS.get(row["species"], "#555555")
        ax.add_patch(
            mpatches.FancyBboxPatch(
                (-0.56, y - 0.36),
                0.20,
                0.72,
                boxstyle="round,pad=0.02,rounding_size=0.04",
                facecolor=sp_color,
                edgecolor="none",
            )
        )

        # Residue tiles for sites 129, 137, 143
        for col_x, (res_col, status_col, _) in zip(col_xs, sites):
            res = str(row[res_col])
            status = str(row[status_col])
            if status == "Wild-type":
                fc, ec, tc = status_colors["wt"], status_colors["wt_edge"], status_colors["wt_text"]
                lw = 1.0
            elif status == "Gap/Not covered":
                fc, ec, tc = status_colors["gap"], status_colors["gap_edge"], status_colors["gap_text"]
                lw = 1.0
            else:
                fc, ec, tc = status_colors["var"], status_colors["var_edge"], status_colors["var_text"]
                lw = 2.0

            ax.add_patch(
                mpatches.FancyBboxPatch(
                    (col_x - 0.40, y - 0.36),
                    0.80,
                    0.72,
                    boxstyle="round,pad=0.02,rounding_size=0.08",
                    facecolor=fc,
                    edgecolor=ec,
                    linewidth=lw,
                )
            )
            ax.text(
                col_x,
                y,
                res,
                ha="center",
                va="center",
                fontsize=10.5,
                fontweight="bold",
                color=tc,
            )

        # Column 3: Length & completeness tag
        len_label = f"{int(row['length_aa'])} aa ({'partial' if row['is_partial'] else 'full'})"
        ax.text(
            3.35,
            y,
            len_label,
            ha="left",
            va="center",
            fontsize=8.5,
            color="#333333",
        )

        # Column 4: Site 143 local motif context & overall call
        ctx143 = str(row["context_143"])
        if row["is_variant"]:
            call_txt = f"{ctx143}  |  {row['classification']}"
            call_color = "#8C1111"
            call_weight = "bold"
        else:
            call_txt = f"{ctx143}  |  Wild-type"
            call_color = "#2E3A3F"
            call_weight = "normal"

        ax.text(
            4.85,
            y,
            call_txt,
            ha="left",
            va="center",
            fontsize=8.5,
            fontweight=call_weight,
            color=call_color,
            family="monospace" if not row["is_variant"] else "DejaVu Sans",
        )

    # Subtle separator lines between species blocks
    prev_sp = None
    for row_idx, row in df.iterrows():
        if prev_sp is not None and row["species"] != prev_sp:
            y_sep = n_rows - row_idx - 0.5
            ax.axhline(y_sep, color="#CFD8DC", linewidth=1.0, linestyle="-", xmin=0.0, xmax=0.99)
        prev_sp = row["species"]

    y_ticks = [n_rows - 1 - i for i in range(n_rows)]
    y_labels = [
        f"{row['accession']}  ({row['species'].split()[0][0]}. {row['species'].split()[1]}, {row['isolate']})"
        for _, row in df.iterrows()
    ]
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels, fontsize=8.4)

    ax.set_xticks([*col_xs, 3.85, 6.20])
    ax.set_xticklabels(
        [s[2] for s in sites] + ["Length / Status", "Site 143 Window & Screening Call"],
        fontsize=9.0,
        fontweight="bold",
    )
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0, pad=6)
    ax.tick_params(axis="y", length=0, pad=6)

    ax.set_xlim(-0.70, 8.35)
    ax.set_ylim(-0.7, n_rows - 0.3)

    for spine in ax.spines.values():
        spine.set_visible(False)

    n_var = int(df["is_variant"].sum())
    n_wt = int((df["classification"] == "Wild-type").sum())
    ax.set_title(
        f"Target-Site Screening of Fungal Mitochondrial Cytochrome b (Qo Pocket: F129, G137, G143)\n"
        f"n = {n_rows} NCBI proteins ({n_wt} Wild-type, {n_var} Resistance-associated variant G143A)",
        pad=26,
        loc="left",
        fontsize=11.5,
    )

    legend_handles = [
        mpatches.Patch(facecolor=status_colors["wt"], edgecolor=status_colors["wt_edge"], label="Wild-type residue"),
        mpatches.Patch(
            facecolor=status_colors["var"],
            edgecolor=status_colors["var_edge"],
            linewidth=1.5,
            label="Resistance-associated variant (G143A)",
        ),
        *[
            mpatches.Patch(facecolor=SPECIES_COLORS[sp], edgecolor="none", label=SPECIES_SHORT[sp])
            for sp in SPECIES_ORDER
        ],
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.45, -0.02),
        ncol=3,
        frameon=True,
        facecolor="#FAFAFA",
        edgecolor="#DDDDDD",
    )

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_shannon_entropy(
    entropy_df: pd.DataFrame,
    ref_map_df: pd.DataFrame,
    alignment: Any,
    out_path: Path,
) -> None:
    """Figure 2: Per-column Shannon entropy profile and Qo pocket conservation detail."""
    fig, (ax_full, ax_zoom) = plt.subplots(
        2,
        1,
        figsize=(11.5, 6.8),
        gridspec_kw={"height_ratios": [1.35, 1.0], "hspace": 0.36},
    )

    cols = entropy_df["alignment_col"].to_numpy()
    raw_h = entropy_df["shannon_entropy"].to_numpy()
    smooth_h = entropy_df["sliding_mean_w9"].to_numpy()
    skipped = entropy_df["skipped_high_gap"].astype(bool).to_numpy()

    # Locate anchor alignment columns dynamically from reference_position_map.csv
    anchor_cols: dict[str, int] = {}
    for _, r in ref_map_df.iterrows():
        anc = str(r.get("conserved_anchor", "")).strip()
        if anc and anc != "nan":
            anchor_cols[anc] = int(r["alignment_col"])

    c129 = anchor_cols["Qo_F129"]
    c137 = anchor_cols["Qo_G137"]
    c143 = anchor_cols["Qo_G143"]
    c_pewy_start = anchor_cols["PEWY_P272"]
    c_pewy_end = anchor_cols["PEWY_Y275"]

    # Panel A: Full alignment entropy profile
    # Shade contiguous skipped (>30% gap) column blocks
    in_block = False
    block_start = 0
    shaded_once = False
    for col_val, is_skip in zip(cols, skipped):
        if is_skip and not in_block:
            in_block = True
            block_start = col_val - 0.5
        elif not is_skip and in_block:
            in_block = False
            ax_full.axvspan(
                block_start,
                col_val - 0.5,
                color="#ECEFF1",
                alpha=0.85,
                label="Skipped (>30% gaps)" if not shaded_once else None,
            )
            shaded_once = True
    if in_block:
        ax_full.axvspan(
            block_start,
            cols[-1] + 0.5,
            color="#ECEFF1",
            alpha=0.85,
            label="Skipped (>30% gaps)" if not shaded_once else None,
        )

    valid_mask = ~np.isnan(raw_h)
    ax_full.bar(
        cols[valid_mask],
        raw_h[valid_mask],
        width=1.0,
        color="#90CAF9",
        alpha=0.55,
        edgecolor="none",
        label="Per-column Shannon entropy (bits)",
    )
    ax_full.plot(
        cols[valid_mask],
        smooth_h[valid_mask],
        color="#0D47A1",
        linewidth=1.8,
        label="9-column centered sliding mean",
    )

    ax_full.axvspan(c_pewy_start - 0.5, c_pewy_end + 0.5, color="#FFE0B2", alpha=0.65, label="PEWY motif (272-275)")

    ymax = float(np.nanmax(raw_h)) * 1.24
    site_markers = [
        (c129, "F129", "#0072B2", 0.94, "right", -3.0),
        (c137, "G137", "#009E73", 0.80, "right", -3.0),
        (c143, "G143 (G143A)", "#D55E00", 0.94, "left", 3.0),
        ((c_pewy_start + c_pewy_end) / 2.0, "PEWY (272-275)", "#E65100", 0.94, "right", -4.0),
    ]
    for xpos, label, color, y_frac, halign, x_off in site_markers:
        ax_full.axvline(xpos, color=color, linestyle="--", linewidth=1.2, alpha=0.9)
        ax_full.text(
            xpos + x_off,
            ymax * y_frac,
            label,
            color=color,
            fontsize=8.4,
            fontweight="bold",
            va="top",
            ha=halign,
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": color, "alpha": 0.92, "lw": 0.8},
        )

    n_valid = int((~skipped).sum())
    n_zero = int(((~skipped) & (entropy_df["shannon_entropy"] == 0.0)).sum())
    mean_h = float(entropy_df.loc[~skipped, "shannon_entropy"].mean())
    ax_full.text(
        0.99,
        0.96,
        f"Valid columns (<=30% gap): {n_valid}/{len(cols)}\n"
        f"Strictly conserved (H = 0): {n_zero} ({n_zero / n_valid:.1%})\n"
        f"Mean valid entropy: {mean_h:.3f} bits",
        transform=ax_full.transAxes,
        ha="right",
        va="top",
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FAFAFA", "edgecolor": "#CFD8DC", "alpha": 0.95},
    )

    ax_full.set_xlim(0, len(cols) + 1)
    ax_full.set_ylim(0, ymax)
    ax_full.set_ylabel("Shannon Entropy (bits)")
    ax_full.set_xlabel("Alignment Column (1-based)")
    ax_full.set_title("A. Cytochrome b Amino Acid Conservation Across Alignment (MAFFT, n = 22)", pad=28)
    ax_full.spines["top"].set_visible(False)
    ax_full.spines["right"].set_visible(False)
    ax_full.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=4,
        fontsize=8.2,
        frameon=True,
        facecolor="white",
        edgecolor="#CFD8DC",
    )

    # Panel B: Zoomed Qo target-site pocket (cols c129 - 4 to c143 + 7)
    z_start = max(1, c129 - 4)
    z_end = min(len(cols), c143 + 7)
    zoom_df = entropy_df[(entropy_df["alignment_col"] >= z_start) & (entropy_df["alignment_col"] <= z_end)].copy()

    z_cols = zoom_df["alignment_col"].to_numpy()
    z_h = zoom_df["shannon_entropy"].fillna(0.0).to_numpy()
    bar_colors = []
    for c in z_cols:
        if c == c143:
            bar_colors.append("#D55E00")
        elif c in (c129, c137):
            bar_colors.append("#009E73")
        else:
            bar_colors.append("#64B5F6")

    ax_zoom.bar(z_cols, z_h, width=0.68, color=bar_colors, edgecolor="#37474F", linewidth=0.6)

    # Annotate canonical reference amino acid and target-site tags above/along x-axis
    x_labels = []
    for _, r in zoom_df.iterrows():
        c = int(r["alignment_col"])
        aa = str(r["reference_aa"])
        if c in (c129, c137, c143):
            x_labels.append(f"{aa}{c}*")
        else:
            x_labels.append(f"{aa}\n{c}")

    ax_zoom.set_xticks(z_cols)
    ax_zoom.set_xticklabels(x_labels, fontsize=8.0)

    # Highlight G143A and conserved flanking motif GYVLPYGQMSLW
    h143 = float(zoom_df.loc[zoom_df["alignment_col"] == c143, "shannon_entropy"].iloc[0])
    ax_zoom.annotate(
        f"G143A polymorphism\n(H = {h143:.3f} bits; 21 G, 1 A)",
        xy=(c143, h143),
        xytext=(c143 + 1.8, max(h143 + 0.35, 0.55)),
        fontsize=8.3,
        fontweight="bold",
        color="#8C1111",
        arrowprops={"arrowstyle": "->", "color": "#8C1111", "lw": 1.1},
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FFF5F5", "edgecolor": "#D55E00", "lw": 0.9},
    )
    ax_zoom.axvspan(c129 + 1.5, c143 - 0.5, color="#E8F5E9", alpha=0.55, zorder=0)
    ax_zoom.text(
        (c129 + 2 + c143 - 1) / 2.0,
        1.12,
        "Strictly conserved flanking Qo motif: GYVLPYGQMSLW (H = 0.00 bits across all 22 sequences)",
        ha="center",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color="#1B5E20",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#81C784", "alpha": 0.92},
    )

    z_ymax = max(float(np.nanmax(z_h)) * 1.35, 1.30)
    ax_zoom.set_ylim(0, z_ymax)
    ax_zoom.set_xlim(z_start - 0.7, z_end + 0.7)
    ax_zoom.set_ylabel("Shannon Entropy (bits)")
    ax_zoom.set_xlabel("Reference Residue & Alignment Column (* marks screened Qo positions 129, 137, 143)")
    ax_zoom.set_title("B. Zoomed Qo Pocket Conservation Profile (Columns 125-150)")
    ax_zoom.spines["top"].set_visible(False)
    ax_zoom.spines["right"].set_visible(False)

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _compute_tree_layout(tree: Phylo.BaseTree.Tree) -> tuple[dict[Any, float], dict[Any, float]]:
    """Compute clean rectangular phylogram (x=distance, y=slot) coordinates for all clades."""
    terminals = tree.get_terminals()
    n_tips = len(terminals)
    y_coords: dict[Any, float] = {tip: float(n_tips - 1 - idx) for idx, tip in enumerate(terminals)}

    def assign_y(clade: Any) -> float:
        if clade in y_coords:
            return y_coords[clade]
        child_ys = [assign_y(child) for child in clade.clades]
        y_coords[clade] = sum(child_ys) / len(child_ys)
        return y_coords[clade]

    assign_y(tree.root)

    x_coords: dict[Any, float] = {tree.root: 0.0}

    def assign_x(clade: Any, parent_x: float) -> None:
        for child in clade.clades:
            bl = float(child.branch_length or 0.0)
            cx = parent_x + max(bl, 0.0)
            x_coords[child] = cx
            assign_x(child, cx)

    assign_x(tree.root, 0.0)
    return x_coords, y_coords


def plot_phylogeny(
    tree_path: Path,
    meta_df: pd.DataFrame,
    screening_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 3: Rooted BLOSUM62 Neighbor-Joining tree with bootstrap support."""
    tree = Phylo.read(tree_path, "newick")
    meta_lookup = meta_df.set_index("accession").to_dict(orient="index")
    scr_lookup = screening_df.set_index("accession").to_dict(orient="index")

    x_coords, y_coords = _compute_tree_layout(tree)
    max_x = max(x_coords.values()) if x_coords else 0.25
    n_tips = len(tree.get_terminals())

    fig, ax = plt.subplots(figsize=(11.5, max(6.8, 0.34 * n_tips + 1.8)))

    # Draw branches
    for clade in tree.find_clades(order="preorder"):
        px = x_coords[clade]
        py = y_coords[clade]
        if clade.clades:
            child_ys = [y_coords[c] for c in clade.clades]
            ax.plot([px, px], [min(child_ys), max(child_ys)], color="#37474F", linewidth=1.35, zorder=2)
            for child in clade.clades:
                cx = x_coords[child]
                cy = y_coords[child]
                ax.plot([px, cx], [cy, cy], color="#37474F", linewidth=1.35, zorder=2)

            # Annotate bootstrap support if internal node has support >= 40
            if clade is not tree.root and clade.confidence is not None and clade.confidence >= 40:
                ax.text(
                    px - max_x * 0.012,
                    py + 0.14,
                    f"{int(round(clade.confidence))}",
                    ha="right",
                    va="bottom",
                    fontsize=7.6,
                    color="#37474F",
                    fontweight="bold",
                    bbox={"boxstyle": "round,pad=0.06", "facecolor": "white", "edgecolor": "none", "alpha": 0.75},
                )

    # Tip markers, dotted alignment guides, and formatted tip labels
    label_x = max_x * 1.07
    for tip in tree.get_terminals():
        acc = str(tip.name)
        tx = x_coords[tip]
        ty = y_coords[tip]
        meta = meta_lookup[acc]
        scr = scr_lookup[acc]
        sp = meta["species"]
        color = SPECIES_COLORS.get(sp, "#333333")
        is_var = scr["classification"] not in ("Wild-type", "Gap/Not covered")

        ax.plot([tx, label_x - max_x * 0.015], [ty, ty], color="#CFD8DC", linestyle=":", linewidth=0.9, zorder=1)
        ax.scatter(
            tx,
            ty,
            s=75 if is_var else 46,
            color="#C92A2A" if is_var else color,
            edgecolor="black" if is_var else "white",
            linewidth=1.0 if is_var else 0.7,
            marker="D" if is_var else "o",
            zorder=4,
        )

        iso = meta["isolate_or_strain"]
        iso_txt = f" | {iso}" if iso and iso != "NA" else ""
        var_tag = "  [G143A]" if is_var else ""
        sp_short = f"{sp.split()[0][0]}. {sp.split()[1]}"
        tip_label = f"{acc} ({sp_short}{iso_txt}){var_tag}"

        ax.text(
            label_x,
            ty,
            tip_label,
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold" if is_var else "normal",
            color="#8C1111" if is_var else "#222222",
        )

    # Scale bar at bottom-left
    scale_len = 0.05
    sb_y = -0.95
    ax.plot([0.0, scale_len], [sb_y, sb_y], color="#222222", linewidth=2.0)
    ax.plot([0.0, 0.0], [sb_y - 0.12, sb_y + 0.12], color="#222222", linewidth=1.5)
    ax.plot([scale_len, scale_len], [sb_y - 0.12, sb_y + 0.12], color="#222222", linewidth=1.5)
    ax.text(scale_len / 2.0, sb_y - 0.35, f"{scale_len:.2f} BLOSUM62 dist.", ha="center", va="top", fontsize=8.3)

    ax.set_xlim(-max_x * 0.06, max_x * 1.82)
    ax.set_ylim(-1.9, n_tips - 0.2)
    ax.axis("off")

    ax.set_title(
        "Rooted BLOSUM62 Neighbor-Joining Phylogeny of Fungal Cytochrome b (500 Bootstrap Replicates)\n"
        "Rooted on Basidiomycete outgroup Puccinia triticina; internal numbers indicate bootstrap support (%)",
        loc="left",
        pad=10,
        fontsize=11.0,
    )

    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=SPECIES_COLORS[sp], markersize=7.5, label=SPECIES_SHORT[sp])
        for sp in SPECIES_ORDER
    ] + [
        plt.Line2D(
            [0],
            [0],
            marker="D",
            color="w",
            markerfacecolor="#C92A2A",
            markeredgecolor="black",
            markersize=7.5,
            label="G143A resistance-associated variant",
        )
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.50, -0.01),
        ncol=3,
        frameon=True,
        facecolor="#FAFAFA",
        edgecolor="#CFD8DC",
        fontsize=8.4,
    )

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_protparam_pca(
    scores_df: pd.DataFrame,
    loadings_df: pd.DataFrame,
    variance_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 4: PCA biplot of ProtParam physicochemical descriptors and variance breakdown."""
    fig, (ax_biplot, ax_var) = plt.subplots(
        1,
        2,
        figsize=(12.2, 5.6),
        gridspec_kw={"width_ratios": [1.45, 1.0], "wspace": 0.30},
    )

    pc1_var = float(variance_df.loc[variance_df["component"] == "PC1", "explained_variance_ratio"].iloc[0]) * 100.0
    pc2_var = float(variance_df.loc[variance_df["component"] == "PC2", "explained_variance_ratio"].iloc[0]) * 100.0

    # Group nearly identical isolates at identical coordinates with tiny jitter note?
    # Keep true coordinates and annotate species clusters + variant clearly.
    for sp in SPECIES_ORDER:
        sub = scores_df[scores_df["species"] == sp]
        color = SPECIES_COLORS[sp]
        for is_part, marker, size in [(False, "o", 72), (True, "^", 76)]:
            pts = sub[sub["is_partial"].astype(bool) == is_part]
            if pts.empty:
                continue
            ax_biplot.scatter(
                pts["PC1"],
                pts["PC2"],
                s=size,
                c=color,
                marker=marker,
                alpha=0.88,
                edgecolor="white",
                linewidth=0.8,
                zorder=3,
            )

    # Highlight G143A variant isolate
    var_pts = scores_df[~scores_df["classification"].isin(["Wild-type", "Gap/Not covered"])]
    for _, vr in var_pts.iterrows():
        ax_biplot.scatter(
            vr["PC1"],
            vr["PC2"],
            s=190,
            facecolors="none",
            edgecolors="#C92A2A",
            linewidth=1.8,
            zorder=4,
        )
        ax_biplot.annotate(
            f"{vr['accession']} (T22.2, G143A)",
            xy=(vr["PC1"], vr["PC2"]),
            xytext=(vr["PC1"] - 0.15, vr["PC2"] + 0.52),
            fontsize=8.3,
            fontweight="bold",
            color="#8C1111",
            ha="center",
            arrowprops={"arrowstyle": "->", "color": "#C92A2A", "lw": 1.1},
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "#FFF5F5", "edgecolor": "#C92A2A", "lw": 0.8},
        )

    # Label identical sequence clusters clearly
    ax_biplot.text(-1.20, 1.35, "F. graminearum\n(7 identical)", fontsize=7.6, color="#006B4E", ha="center", fontweight="bold")
    ax_biplot.text(2.04, -0.02, "M. oryzae WT\n(n=3 identical)", fontsize=7.5, color="#A84300", ha="center", va="top", fontweight="bold")

    # Biplot loading arrows scaled to score span
    max_score = max(
        float(scores_df["PC1"].abs().max()),
        float(scores_df["PC2"].abs().max()),
        1.0,
    )
    arrow_scale = max_score * 0.82
    feature_labels = {
        "pI": "pI",
        "GRAVY": "GRAVY",
        "aromaticity": "Aromaticity",
        "instability_index": "Instability index",
    }
    label_offsets = {
        "pI": (-0.15, -0.18),
        "GRAVY": (-0.18, 0.14),
        "aromaticity": (-0.28, 0.22),
        "instability_index": (0.0, 0.20),
    }
    for _, lr in loadings_df.iterrows():
        feat = str(lr["feature"])
        dx = float(lr["PC1"]) * arrow_scale
        dy = float(lr["PC2"]) * arrow_scale
        ax_biplot.arrow(
            0.0,
            0.0,
            dx,
            dy,
            head_width=0.10,
            head_length=0.12,
            fc="#263238",
            ec="#263238",
            linewidth=1.2,
            alpha=0.85,
            zorder=2,
            length_includes_head=True,
        )
        off_x, off_y = label_offsets.get(feat, (0.0, 0.15))
        ax_biplot.text(
            dx + off_x,
            dy + off_y,
            feature_labels.get(feat, feat),
            fontsize=8.5,
            fontweight="bold",
            color="#263238",
            ha="center",
            va="center",
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "#CFD8DC", "alpha": 0.90, "lw": 0.6},
        )

    ax_biplot.axhline(0.0, color="#CFD8DC", linestyle="--", linewidth=0.9, zorder=1)
    ax_biplot.axvline(0.0, color="#CFD8DC", linestyle="--", linewidth=0.9, zorder=1)
    ax_biplot.set_xlim(-max_score * 1.25, max_score * 1.25)
    ax_biplot.set_ylim(-max_score * 1.18, max_score * 1.18)
    ax_biplot.set_xlabel(f"PC1 ({pc1_var:.1f}% variance explained)")
    ax_biplot.set_ylabel(f"PC2 ({pc2_var:.1f}% variance explained)")
    ax_biplot.set_title("A. PCA Biplot of ProtParam Descriptors (Standardized)")
    ax_biplot.spines["top"].set_visible(False)
    ax_biplot.spines["right"].set_visible(False)

    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=SPECIES_COLORS[sp], markersize=7.5, label=SPECIES_SHORT[sp])
        for sp in SPECIES_ORDER
    ] + [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#555555", markersize=7.0, label="Full-length CDS"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#555555", markersize=7.2, label="Partial CDS"),
    ]
    ax_biplot.legend(
        handles=legend_handles,
        loc="lower right",
        fontsize=7.8,
        frameon=True,
        facecolor="#FAFAFA",
        edgecolor="#CFD8DC",
    )

    # Panel B: Variance explained scree & cumulative curve
    comps = variance_df["component"].tolist()
    ind_pct = (variance_df["explained_variance_ratio"] * 100.0).to_numpy()
    cum_pct = (variance_df["cumulative_variance_ratio"] * 100.0).to_numpy()
    x_pos = np.arange(len(comps))

    bars = ax_var.bar(x_pos, ind_pct, width=0.55, color="#5C9AD2", edgecolor="#1E4E79", label="Individual PC (%)")
    ax_var.plot(x_pos, cum_pct, color="#D55E00", marker="o", linewidth=2.0, label="Cumulative (%)")

    for idx, (x, iv, cv) in enumerate(zip(x_pos, ind_pct, cum_pct)):
        if iv >= 15.0:
            ax_var.text(x, iv * 0.5, f"{iv:.1f}%", ha="center", va="center", fontsize=8.3, color="white", fontweight="bold")
        else:
            ax_var.text(x, iv + 2.0, f"{iv:.1f}%", ha="center", va="bottom", fontsize=8.3, color="#1E4E79", fontweight="bold")
        if idx > 0:
            ax_var.text(x, cv + 3.0, f"{cv:.1f}%", ha="center", va="bottom", fontsize=8.2, color="#A84300", fontweight="bold")
        else:
            ax_var.text(x - 0.04, cv + 3.5, f"Cum: {cv:.1f}%", ha="center", va="bottom", fontsize=8.0, color="#A84300", fontweight="bold")

    ax_var.set_xticks(x_pos)
    ax_var.set_xticklabels(comps, fontweight="bold")
    ax_var.set_ylim(0, 114)
    ax_var.set_ylabel("Variance Explained (%)")
    ax_var.set_xlabel("Principal Component")
    ax_var.set_title("B. Scree & Cumulative Variance (4 Intensive ProtParam Features)")
    ax_var.spines["top"].set_visible(False)
    ax_var.spines["right"].set_visible(False)
    ax_var.legend(loc="center right", frameon=True, facecolor="#FAFAFA", edgecolor="#CFD8DC")

    fig.suptitle(
        "Physicochemical Descriptor PCA of Fungal Cytochrome b Proteins (pI, GRAVY, Aromaticity, Instability Index)",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    required = [METADATA_CSV, ALIGNED_FASTA, REF_MAP_CSV, SCREENING_CSV, ENTROPY_CSV, TREE_NWK]
    missing = [p for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Required Phase 1/2 inputs missing: " + ", ".join(str(p) for p in missing)
        )

    configure_plot_style()

    meta_df = pd.read_csv(METADATA_CSV, keep_default_na=False)
    meta_df["is_partial"] = meta_df["is_partial"].astype(str).str.lower() == "true"
    screening_df = pd.read_csv(SCREENING_CSV, keep_default_na=False)
    entropy_df = pd.read_csv(ENTROPY_CSV)
    ref_map_df = pd.read_csv(REF_MAP_CSV, keep_default_na=False)
    alignment = AlignIO.read(ALIGNED_FASTA, "fasta")

    scores_df, loadings_df, variance_df = run_protparam_pca(meta_df, screening_df)
    scores_df.to_csv(PCA_SCORES_CSV, index=False)
    loadings_df.to_csv(PCA_LOADINGS_CSV, index=False)
    variance_df.to_csv(PCA_VARIANCE_CSV, index=False)
    logger.info("Saved ProtParam PCA tables to %s, %s, and %s", PCA_SCORES_CSV, PCA_LOADINGS_CSV, PCA_VARIANCE_CSV)

    plot_target_site_screening(screening_df, meta_df, FIG_TARGET_SITE_SCREENING)
    logger.info("Saved Figure 1 to %s", FIG_TARGET_SITE_SCREENING)

    plot_shannon_entropy(entropy_df, ref_map_df, alignment, FIG_ENTROPY)
    logger.info("Saved Figure 2 to %s", FIG_ENTROPY)

    plot_phylogeny(TREE_NWK, meta_df, screening_df, FIG_PHYLOGENY)
    logger.info("Saved Figure 3 to %s", FIG_PHYLOGENY)

    plot_protparam_pca(scores_df, loadings_df, variance_df, FIG_PCA)
    logger.info("Saved Figure 4 to %s", FIG_PCA)


if __name__ == "__main__":
    main()
