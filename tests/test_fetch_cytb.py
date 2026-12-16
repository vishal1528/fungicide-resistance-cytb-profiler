"""Tests for Phase 1: NCBI CYTB sequence fetching, filtering, and data integrity."""

from __future__ import annotations

import pandas as pd
import pytest
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqFeature import FeatureLocation, SeqFeature
from Bio.SeqRecord import SeqRecord

from tests.conftest import DATA_DIR


def _make_gb_record(
    acc: str,
    desc: str,
    seq: str,
    product: str = "cytochrome b",
    organelle: str = "mitochondrion",
) -> SeqRecord:
    rec = SeqRecord(Seq(seq), id=acc, description=desc)
    rec.annotations["organism"] = "Zymoseptoria tritici"
    source_quals = {"organelle": [organelle]} if organelle else {}
    rec.features.append(SeqFeature(FeatureLocation(0, len(seq)), type="source", qualifiers=source_quals))
    rec.features.append(SeqFeature(FeatureLocation(0, len(seq)), type="CDS", qualifiers={"product": [product]}))
    return rec


def _synthetic_cytb_seq(r129: str = "F", r137: str = "G", r143: str = "G", with_pewy: bool = True) -> str:
    prefix = "M" * 128
    qo = f"{r129}LGYVLPY{r137}QMSLW{r143}ATVIT"
    mid = "A" * 120
    pewy = "PEWYLLPFY" if with_pewy else "AAAAAAAAA"
    tail = "L" * 80
    return prefix + qo + mid + pewy + tail


def test_build_species_query(fetch_mod) -> None:
    q = fetch_mod.build_species_query(["Magnaporthe oryzae", "Pyricularia oryzae"])
    assert '"Magnaporthe oryzae"[Organism]' in q
    assert '"Pyricularia oryzae"[Organism]' in q
    assert '"cytochrome b"[Title]' in q
    assert "cob[Gene Name]" in q


def test_is_true_cytb_filtering(fetch_mod) -> None:
    seq = _synthetic_cytb_seq()

    valid = _make_gb_record("TEST1.1", "cytochrome b (mitochondrion) [Zymoseptoria tritici]", seq)
    ok, reason = fetch_mod._is_true_cytb(valid)
    assert ok is True
    assert reason == "ok"

    sdh = _make_gb_record("TEST2.1", "succinate dehydrogenase cytochrome b subunit", seq, product="sdh3")
    ok_sdh, reason_sdh = fetch_mod._is_true_cytb(sdh)
    assert ok_sdh is False
    assert "excluded_keyword" in reason_sdh

    endo = _make_gb_record("TEST3.1", "cytochrome b intron endonuclease", seq, product="LAGLIDADG endonuclease")
    ok_endo, _ = fetch_mod._is_true_cytb(endo)
    assert ok_endo is False

    nuclear = _make_gb_record(
        "TEST4.1",
        "cytochrome b [Zymoseptoria tritici]",
        seq,
        product="cytochrome b",
        organelle="",
    )
    ok_nuc, reason_nuc = fetch_mod._is_true_cytb(nuclear)
    assert ok_nuc is False
    assert reason_nuc == "non_mitochondrial_source"

    oxidored = _make_gb_record(
        "TEST5.1",
        "ubiquinol-cytochrome c oxidoreductase apocytochrome b (mitochondrion)",
        seq,
        product="ubiquinol cytochrome c oxidoreductase apocytochrome b",
    )
    ok_ox, _ = fetch_mod._is_true_cytb(oxidored)
    assert ok_ox is True


def test_detect_qo_context_variants(fetch_mod) -> None:
    wt = _synthetic_cytb_seq("F", "G", "G", with_pewy=True)
    covers, is_var, summary = fetch_mod._detect_qo_context(wt)
    assert covers is True
    assert is_var is False
    assert summary == "F129=F,G137=G,G143=G"

    g143a = _synthetic_cytb_seq("F", "G", "A", with_pewy=True)
    covers_a, is_var_a, summary_a = fetch_mod._detect_qo_context(g143a)
    assert covers_a is True
    assert is_var_a is True
    assert summary_a == "F129=F,G137=G,G143=A"

    f129l = _synthetic_cytb_seq("L", "G", "G", with_pewy=True)
    covers_l, is_var_l, summary_l = fetch_mod._detect_qo_context(f129l)
    assert covers_l is True
    assert is_var_l is True
    assert summary_l == "F129=L,G137=G,G143=G"

    no_pewy = _synthetic_cytb_seq("F", "G", "G", with_pewy=False)
    covers_np, _, reason_np = fetch_mod._detect_qo_context(no_pewy)
    assert covers_np is False
    assert reason_np == "missing_pewy_270"


def test_real_data_artifacts_present_and_consistent(fetch_mod) -> None:
    fasta_path = DATA_DIR / "raw_cytb_proteins.fasta"
    meta_path = DATA_DIR / "protein_metadata.csv"
    log_path = DATA_DIR / "fetch_log.txt"

    assert fasta_path.exists()
    assert meta_path.exists()
    assert log_path.exists()

    records = list(SeqIO.parse(fasta_path, "fasta"))
    meta_df = pd.read_csv(meta_path, keep_default_na=False)

    assert len(records) == len(meta_df) == 22
    fasta_accs = [rec.id.split("|", 1)[0] for rec in records]
    assert fasta_accs == meta_df["accession"].tolist()
    assert "YDX54177.1" in fasta_accs
    assert "AAP81933.1" in fasta_accs

    expected_species = {
        "Magnaporthe oryzae",
        "Zymoseptoria tritici",
        "Fusarium graminearum",
        "Puccinia triticina",
    }
    assert set(meta_df["species"]) == expected_species

    for rec in records:
        seq_str = str(rec.seq).upper()
        assert set(seq_str).issubset(fetch_mod.STANDARD_AA)
        assert len(seq_str) >= 200


@pytest.mark.ncbi
def test_live_ncbi_fetch_matches_stored_records(fetch_mod) -> None:
    client = fetch_mod.RateLimitedEntrez(email=fetch_mod.ENTREZ_EMAIL)
    gb_records = client.efetch_genbank(["YDX54177.1", "AAP81933.1"])
    by_id = {rec.id: str(rec.seq).rstrip("*") for rec in gb_records}

    stored = {
        rec.id.split("|", 1)[0]: str(rec.seq)
        for rec in SeqIO.parse(DATA_DIR / "raw_cytb_proteins.fasta", "fasta")
    }
    assert by_id["YDX54177.1"] == stored["YDX54177.1"]
    assert by_id["AAP81933.1"] == stored["AAP81933.1"]
