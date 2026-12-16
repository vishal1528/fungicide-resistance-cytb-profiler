"""Tests for Phase 2: MSA anchor verification, target-site screening, entropy, and NJ tree."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from Bio import AlignIO, Phylo
from Bio.Align import MultipleSeqAlignment
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

from tests.conftest import DATA_DIR, RESULTS_DIR


def _build_mini_alignment(
    mutate_143: str = "A",
    corrupt_anchor: bool = False,
) -> tuple[MultipleSeqAlignment, pd.DataFrame]:
    """Construct a minimal canonical-coordinate alignment for unit tests."""
    # Length 280 with leading gap at col 1 for testing ref offset mapping (ref len = 279)
    def make_seq(r129: str = "F", r137: str = "G", r143: str = "G", mut_tail: str = "A") -> str:
        chars = ["A"] * 280
        # Col 1 is an insertion gap in ref; col 130 maps to ref pos 129
        chars[129] = r129
        chars[130] = "L"
        for offset, aa in enumerate("GYVLPY"):
            chars[131 + offset] = aa
        chars[137] = r137
        for offset, aa in enumerate("QMSLW"):
            chars[138 + offset] = aa
        chars[143] = r143
        for offset, aa in enumerate("PEWY"):
            chars[272 + offset] = aa
        chars[200] = mut_tail
        return "".join(chars)

    ref_seq = "-" + make_seq("F", "G", "G", "A")[1:]
    wt2_seq = "-" + make_seq("F", "G", "G", "T")[1:]
    if corrupt_anchor:
        # Corrupt G137 across non-ref sequences to trigger anchor verification failure
        s2_seq = "-" + make_seq("F", "R", mutate_143, "V")[1:]
        s3_seq = "-" + make_seq("F", "R", "G", "I")[1:]
        s4_seq = "-" + make_seq("F", "R", "G", "L")[1:]
    else:
        s2_seq = "-" + make_seq("F", "G", mutate_143, "V")[1:]
        s3_seq = "-" + make_seq("F", "G", "G", "I")[1:]
        s4_seq = "-" + make_seq("F", "G", "G", "L")[1:]

    records = [
        SeqRecord(Seq(ref_seq), id="AAP81933.1|Zymoseptoria_tritici|ST1", description=""),
        SeqRecord(Seq(wt2_seq), id="WT2.1|Zymoseptoria_tritici|WT2", description=""),
        SeqRecord(Seq(s2_seq), id="VAR1.1|Magnaporthe_oryzae|T22.2", description=""),
        SeqRecord(Seq(s3_seq), id="OUT1.1|Puccinia_triticina|Out1", description=""),
        SeqRecord(Seq(s4_seq), id="OUT2.1|Puccinia_triticina|Out2", description=""),
    ]
    meta_df = pd.DataFrame(
        [
            {"accession": "AAP81933.1", "species": "Zymoseptoria tritici", "isolate_or_strain": "ST1", "is_partial": False},
            {"accession": "WT2.1", "species": "Zymoseptoria tritici", "isolate_or_strain": "WT2", "is_partial": False},
            {"accession": "VAR1.1", "species": "Magnaporthe oryzae", "isolate_or_strain": "T22.2", "is_partial": True},
            {"accession": "OUT1.1", "species": "Puccinia triticina", "isolate_or_strain": "Out1", "is_partial": False},
            {"accession": "OUT2.1", "species": "Puccinia triticina", "isolate_or_strain": "Out2", "is_partial": False},
        ]
    )
    return MultipleSeqAlignment(records), meta_df


def test_reference_position_map_handles_gaps(align_mod) -> None:
    aln, _ = _build_mini_alignment()
    rows, ref_to_col = align_mod.build_reference_position_map(aln[0])
    assert len(rows) == 280
    assert rows[0]["reference_aa"] == "-"
    assert rows[0]["reference_pos"] == ""
    # Because col 1 is '-', ref pos 129 is at 1-based alignment col 130
    assert ref_to_col[129] == 130
    assert ref_to_col[137] == 138
    assert ref_to_col[143] == 144
    assert ref_to_col[272] == 273
    assert rows[129]["conserved_anchor"] == "Qo_F129"
    assert rows[143]["conserved_anchor"] == "Qo_G143"


def test_verify_anchors_detects_corruption(align_mod) -> None:
    aln_ok, _ = _build_mini_alignment()
    _, ref_to_col = align_mod.build_reference_position_map(aln_ok[0])
    align_mod.verify_anchors(aln_ok, aln_ok[0], ref_to_col)

    aln_bad, _ = _build_mini_alignment(corrupt_anchor=True)
    _, ref_to_col_bad = align_mod.build_reference_position_map(aln_bad[0])
    with pytest.raises(RuntimeError, match="Alignment anchor check failed"):
        align_mod.verify_anchors(aln_bad, aln_bad[0], ref_to_col_bad)


def test_screen_isolates_calls(align_mod) -> None:
    aln, meta_df = _build_mini_alignment(mutate_143="A")
    _, ref_to_col = align_mod.build_reference_position_map(aln[0])
    rows = align_mod.screen_isolates(aln, meta_df, ref_to_col)
    by_acc = {r["accession"]: r for r in rows}

    assert by_acc["AAP81933.1"]["classification"] == "Wild-type"
    assert by_acc["AAP81933.1"]["coverage_flag"] == "Full Qo site coverage"
    assert by_acc["VAR1.1"]["res_143"] == "A"
    assert by_acc["VAR1.1"]["classification"] == "Resistance-associated variant (G143A)"
    assert by_acc["VAR1.1"]["coverage_flag"] == "Full Qo site coverage (partial protein)"


def test_compute_shannon_entropy_math(align_mod) -> None:
    records = [
        SeqRecord(Seq("AG-A"), id="S1"),
        SeqRecord(Seq("AA-A"), id="S2"),
        SeqRecord(Seq("AG--"), id="S3"),
        SeqRecord(Seq("AA--"), id="S4"),
    ]
    aln = MultipleSeqAlignment(records)
    ref_map_rows = [
        {"alignment_col": 1, "reference_pos": 1, "reference_aa": "A"},
        {"alignment_col": 2, "reference_pos": 2, "reference_aa": "G"},
        {"alignment_col": 3, "reference_pos": "", "reference_aa": "-"},
        {"alignment_col": 4, "reference_pos": 3, "reference_aa": "A"},
    ]
    df = align_mod.compute_shannon_entropy(aln, ref_map_rows)

    # Col 1: 4/4 A -> H = 0.0
    assert df.loc[0, "shannon_entropy"] == 0.0
    # Col 2: 2 G, 2 A -> H = 1.0 bit
    assert math.isclose(df.loc[1, "shannon_entropy"], 1.0, rel_tol=1e-6)
    # Col 3: 100% gaps -> skipped
    assert bool(df.loc[2, "skipped_high_gap"]) is True
    assert np.isnan(df.loc[2, "shannon_entropy"])
    # Col 4: 50% gaps (>30%) -> skipped
    assert bool(df.loc[3, "skipped_high_gap"]) is True


def test_build_rooted_nj_tree_subset(align_mod) -> None:
    aln, meta_df = _build_mini_alignment(mutate_143="A")
    tree = align_mod.build_rooted_nj_tree(aln, meta_df, n_replicates=4)
    tip_names = {tip.name for tip in tree.get_terminals()}
    assert tip_names == {"AAP81933.1", "WT2.1", "VAR1.1", "OUT1.1", "OUT2.1"}
    for clade in tree.find_clades():
        assert clade.branch_length >= 0.0


def test_phase2_outputs_on_real_dataset(align_mod) -> None:
    assert (RESULTS_DIR / "aligned_cytb.fasta").exists()
    assert (RESULTS_DIR / "reference_position_map.csv").exists()
    assert (RESULTS_DIR / "target_site_screening.csv").exists()
    assert not (RESULTS_DIR / "resistance_screening_report.csv").exists()
    assert (RESULTS_DIR / "site_entropy.csv").exists()
    assert (RESULTS_DIR / "cytb_phylogeny.nwk").exists()
    assert (RESULTS_DIR / "alignment_summary.txt").exists()

    aln = AlignIO.read(RESULTS_DIR / "aligned_cytb.fasta", "fasta")
    assert len(aln) == 22

    scr_df = pd.read_csv(RESULTS_DIR / "target_site_screening.csv", keep_default_na=False)
    assert len(scr_df) == 22
    variants = scr_df[scr_df["classification"] != "Wild-type"]
    assert variants["accession"].tolist() == ["YDX54177.1"]
    assert variants["res_143"].tolist() == ["A"]
    assert variants["classification"].tolist() == ["Resistance-associated variant (G143A)"]

    ent_df = pd.read_csv(RESULTS_DIR / "site_entropy.csv")
    assert len(ent_df) == aln.get_alignment_length()
    h129 = float(ent_df.loc[ent_df["alignment_col"] == 129, "shannon_entropy"].iloc[0])
    h137 = float(ent_df.loc[ent_df["alignment_col"] == 137, "shannon_entropy"].iloc[0])
    h143 = float(ent_df.loc[ent_df["alignment_col"] == 143, "shannon_entropy"].iloc[0])
    assert h129 == 0.0
    assert h137 == 0.0
    expected_h143 = -((21 / 22) * math.log2(21 / 22) + (1 / 22) * math.log2(1 / 22))
    assert math.isclose(h143, expected_h143, abs_tol=1e-5)

    tree = Phylo.read(RESULTS_DIR / "cytb_phylogeny.nwk", "newick")
    meta_df = pd.read_csv(DATA_DIR / "protein_metadata.csv", keep_default_na=False)
    assert {t.name for t in tree.get_terminals()} == set(meta_df["accession"])

    summary_text = (RESULTS_DIR / "alignment_summary.txt").read_text(encoding="utf-8")
    assert "MAFFT" in summary_text
    assert "AAP81933.1" in summary_text
