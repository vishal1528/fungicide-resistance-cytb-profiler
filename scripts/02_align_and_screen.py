"""Phase 2: Multiple sequence alignment, Qo anchor verification, resistance screening,
Shannon entropy calculation, and bootstrap Neighbor-Joining phylogeny.

Author: Vishal Prasad (B.Sc. Life Sciences, Dyal Singh College, University of Delhi)
"""

from __future__ import annotations

import csv
import io
import logging
import math
import os
import random
import re
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from Bio import AlignIO, Phylo, SeqIO
from Bio.Align import MultipleSeqAlignment, PairwiseAligner
from Bio.Phylo import Consensus
from Bio.Phylo.TreeConstruction import DistanceCalculator, DistanceTreeConstructor
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

RAW_FASTA = DATA_DIR / "raw_cytb_proteins.fasta"
METADATA_CSV = DATA_DIR / "protein_metadata.csv"

ALIGNED_FASTA = RESULTS_DIR / "aligned_cytb.fasta"
REF_MAP_CSV = RESULTS_DIR / "reference_position_map.csv"
SCREENING_CSV = RESULTS_DIR / "target_site_screening.csv"
ENTROPY_CSV = RESULTS_DIR / "site_entropy.csv"
TREE_NWK = RESULTS_DIR / "cytb_phylogeny.nwk"
ALIGNMENT_SUMMARY_TXT = RESULTS_DIR / "alignment_summary.txt"

PREFERRED_REF_ACCESSION = "AAP81933.1"  # Zymoseptoria tritici AY247413.1 canonical CYTB
OUTGROUP_SPECIES = "Puccinia triticina"
ENTROPY_MAX_GAP_FRACTION = 0.30
ENTROPY_WINDOW_SIZE = 9
BOOTSTRAP_REPLICATES = 500
RANDOM_SEED = 42

# Wild-type and canonical QoI resistance-associated substitutions at CYTB Qo sites
SITE_DEFINITIONS = {
    129: {"wt": "F", "known_resistant": {"L": "F129L"}},
    137: {"wt": "G", "known_resistant": {"R": "G137R"}},
    143: {"wt": "G", "known_resistant": {"A": "G143A", "S": "G143S"}},
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def _find_local_executable(candidates: list[str], bundled_relpath: Path | None = None) -> Path | None:
    for name in candidates:
        found = shutil.which(name)
        if found:
            return Path(found)
    if bundled_relpath is not None:
        full = PROJECT_ROOT / bundled_relpath
        if full.exists():
            return full
    return None


def _run_mafft(exe_path: Path, in_fasta: Path, out_fasta: Path) -> str:
    """Run local MAFFT (including Windows portable mafft.bat) and return version string."""
    rel_in = os.path.relpath(in_fasta, PROJECT_ROOT)
    rel_out = os.path.relpath(out_fasta, PROJECT_ROOT)

    if exe_path.suffix.lower() == ".bat":
        ver_cmd = ["cmd.exe", "/C", str(exe_path), "--version"]
        aln_cmd = ["cmd.exe", "/C", str(exe_path), "--auto", "--out", rel_out, rel_in]
    else:
        ver_cmd = [str(exe_path), "--version"]
        aln_cmd = [str(exe_path), "--auto", "--out", rel_out, rel_in]

    ver_proc = subprocess.run(ver_cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, check=False)
    ver_text = (ver_proc.stdout + "\n" + ver_proc.stderr).strip().splitlines()
    version_line = next((ln.strip() for ln in reversed(ver_text) if ln.strip().startswith("v")), "unknown")

    res = subprocess.run(aln_cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not out_fasta.exists() or out_fasta.stat().st_size == 0:
        raise RuntimeError(f"MAFFT failed (code {res.returncode}): {res.stderr}")
    return f"MAFFT {version_line} ({exe_path.name})"


def _run_muscle(exe_path: Path, in_fasta: Path, out_fasta: Path) -> str:
    ver_proc = subprocess.run([str(exe_path), "-version"], capture_output=True, text=True, check=False)
    ver = (ver_proc.stdout or ver_proc.stderr).strip().splitlines()[0] if (ver_proc.stdout or ver_proc.stderr) else "unknown"
    # Support both MUSCLE v5 (-align / -output) and v3 (-in / -out)
    cmd_v5 = [str(exe_path), "-align", str(in_fasta), "-output", str(out_fasta)]
    res = subprocess.run(cmd_v5, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not out_fasta.exists() or out_fasta.stat().st_size == 0:
        cmd_v3 = [str(exe_path), "-in", str(in_fasta), "-out", str(out_fasta)]
        res = subprocess.run(cmd_v3, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not out_fasta.exists():
            raise RuntimeError(f"MUSCLE failed: {res.stderr}")
    return f"MUSCLE ({ver})"


def _run_clustalo(exe_path: Path, in_fasta: Path, out_fasta: Path) -> str:
    ver_proc = subprocess.run([str(exe_path), "--version"], capture_output=True, text=True, check=False)
    ver = ver_proc.stdout.strip() or "unknown"
    res = subprocess.run(
        [str(exe_path), "-i", str(in_fasta), "-o", str(out_fasta), "--force"],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0 or not out_fasta.exists():
        raise RuntimeError(f"Clustal Omega failed: {res.stderr}")
    return f"Clustal Omega {ver}"


def _run_ebi_rest(in_fasta: Path, out_fasta: Path) -> str:
    """Fallback alignment via EMBL-EBI MAFFT REST API."""
    fasta_text = in_fasta.read_text(encoding="utf-8")
    base_url = "https://www.ebi.ac.uk/Tools/services/rest/mafft"
    resp = requests.post(
        f"{base_url}/run",
        data={"email": "vp6345980@gmail.com", "sequence": fasta_text, "format": "fasta"},
        timeout=30,
    )
    resp.raise_for_status()
    job_id = resp.text.strip()
    for _ in range(40):
        time.sleep(3)
        st = requests.get(f"{base_url}/status/{job_id}", timeout=20)
        st.raise_for_status()
        status = st.text.strip()
        if status == "FINISHED":
            aln = requests.get(f"{base_url}/result/{job_id}/out", timeout=30)
            aln.raise_for_status()
            out_fasta.write_text(aln.text, encoding="utf-8")
            return f"EBI REST MAFFT (job {job_id})"
        if status in ("ERROR", "FAILURE", "NOT_FOUND"):
            raise RuntimeError(f"EBI REST MAFFT job failed with status: {status}")
    raise TimeoutError("EBI REST MAFFT timed out")


def _run_biopython_fallback(in_fasta: Path, out_fasta: Path) -> str:
    """Pure-Python star progressive alignment fallback using Biopython PairwiseAligner."""
    records = list(SeqIO.parse(in_fasta, "fasta"))
    ref = max(records, key=lambda r: len(r.seq))
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -5.0
    aligner.extend_gap_score = -0.5

    ref_seq = str(ref.seq)
    # Build gap insertions relative to ref
    pairwise_aligned: list[tuple[SeqRecord, str, str]] = []
    insert_slots = [0] * (len(ref_seq) + 1)

    for rec in records:
        aln = aligner.align(ref_seq, str(rec.seq))[0]
        a_ref, a_qry = aln[0], aln[1]
        pairwise_aligned.append((rec, a_ref, a_qry))
        # Count max insertion runs before each ref position
        ref_pos = 0
        run = 0
        for ch_r in a_ref:
            if ch_r == "-":
                run += 1
            else:
                insert_slots[ref_pos] = max(insert_slots[ref_pos], run)
                run = 0
                ref_pos += 1
        insert_slots[len(ref_seq)] = max(insert_slots[len(ref_seq)], run)

    out_records: list[SeqRecord] = []
    for rec, a_ref, a_qry in pairwise_aligned:
        # Collect insertions per slot
        slots_ins: list[list[str]] = [[] for _ in range(len(ref_seq) + 1)]
        slot_res: list[str] = [""] * len(ref_seq)
        ref_pos = 0
        for ch_r, ch_q in zip(a_ref, a_qry):
            if ch_r == "-":
                slots_ins[ref_pos].append(ch_q)
            else:
                slot_res[ref_pos] = ch_q
                ref_pos += 1

        chars: list[str] = []
        for idx in range(len(ref_seq)):
            ins = slots_ins[idx]
            chars.extend(ins)
            chars.extend(["-"] * (insert_slots[idx] - len(ins)))
            chars.append(slot_res[idx])
        tail_ins = slots_ins[len(ref_seq)]
        chars.extend(tail_ins)
        chars.extend(["-"] * (insert_slots[len(ref_seq)] - len(tail_ins)))
        out_records.append(SeqRecord(Seq("".join(chars)), id=rec.id, description=""))

    SeqIO.write(out_records, out_fasta, "fasta")
    return "Biopython PairwiseAligner (star-MSA fallback)"


def run_alignment(in_fasta: Path, out_fasta: Path) -> str:
    """Execute MSA using the fallback chain: mafft > muscle > clustalo > EBI REST > Biopython."""
    mafft_exe = _find_local_executable(["mafft", "mafft.bat"], Path(".venv/tools/mafft-win/mafft.bat"))
    if mafft_exe:
        try:
            return _run_mafft(mafft_exe, in_fasta, out_fasta)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Local MAFFT failed (%s); trying next aligner...", exc)

    muscle_exe = _find_local_executable(["muscle", "muscle.exe"])
    if muscle_exe:
        try:
            return _run_muscle(muscle_exe, in_fasta, out_fasta)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Local MUSCLE failed (%s); trying next aligner...", exc)

    clustalo_exe = _find_local_executable(["clustalo", "clustalo.exe"])
    if clustalo_exe:
        try:
            return _run_clustalo(clustalo_exe, in_fasta, out_fasta)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Local ClustalO failed (%s); trying next aligner...", exc)

    try:
        return _run_ebi_rest(in_fasta, out_fasta)
    except Exception as exc:  # noqa: BLE001
        logger.warning("EBI REST aligner failed (%s); falling back to Biopython PairwiseAligner...", exc)

    return _run_biopython_fallback(in_fasta, out_fasta)


def _acc_from_record_id(record_id: str) -> str:
    return record_id.split("|", 1)[0].strip()


def select_reference_record(alignment: MultipleSeqAlignment, meta_df: pd.DataFrame) -> SeqRecord:
    """Select canonical reference CYTB sequence (Zymoseptoria tritici AAP81933.1 / AY247413.1)."""
    by_acc = {_acc_from_record_id(rec.id): rec for rec in alignment}
    if PREFERRED_REF_ACCESSION in by_acc:
        return by_acc[PREFERRED_REF_ACCESSION]

    # Fallback: full-length Zymoseptoria tritici sequence matching canonical F129/G137/G143/PEWY coords
    zt_accs = meta_df.loc[
        (meta_df["species"] == "Zymoseptoria tritici") & (~meta_df["is_partial"]), "accession"
    ].tolist()
    for acc in zt_accs:
        rec = by_acc.get(acc)
        if rec is None:
            continue
        ungapped = str(rec.seq).replace("-", "")
        if (
            len(ungapped) >= 388
            and ungapped[128] == "F"
            and ungapped[136] == "G"
            and ungapped[142] == "G"
            and ungapped[271:275] == "PEWY"
        ):
            return rec
    raise RuntimeError("Could not locate documented Zymoseptoria tritici reference CYTB sequence in alignment.")


def build_reference_position_map(ref_rec: SeqRecord) -> tuple[list[dict[str, Any]], dict[int, int]]:
    """Map 1-based alignment columns to 1-based reference residue coordinates."""
    ref_acc = _acc_from_record_id(ref_rec.id)
    anchor_labels = {
        129: "Qo_F129",
        137: "Qo_G137",
        143: "Qo_G143",
        272: "PEWY_P272",
        273: "PEWY_E273",
        274: "PEWY_W274",
        275: "PEWY_Y275",
    }

    rows: list[dict[str, Any]] = []
    ref_to_col: dict[int, int] = {}
    ref_pos = 0
    for col_idx, aa in enumerate(str(ref_rec.seq), start=1):
        if aa != "-":
            ref_pos += 1
            ref_to_col[ref_pos] = col_idx
            rows.append(
                {
                    "alignment_col": col_idx,
                    "reference_accession": ref_acc,
                    "reference_pos": ref_pos,
                    "reference_aa": aa,
                    "conserved_anchor": anchor_labels.get(ref_pos, ""),
                }
            )
        else:
            rows.append(
                {
                    "alignment_col": col_idx,
                    "reference_accession": ref_acc,
                    "reference_pos": "",
                    "reference_aa": "-",
                    "conserved_anchor": "",
                }
            )
    return rows, ref_to_col


def verify_anchors(alignment: MultipleSeqAlignment, ref_rec: SeqRecord, ref_to_col: dict[int, int]) -> None:
    """Verify conserved flanking Qo motifs (129, 137, 143, PEWY ~270) in reference and alignment."""
    ref_ungapped = str(ref_rec.seq).replace("-", "")
    n_seqs = len(alignment)

    # 1. Verify exact residues in the canonical reference sequence
    checks = [
        (129, "F", "Qo F129"),
        (137, "G", "Qo G137"),
        (143, "G", "Qo G143"),
    ]
    for pos, expected, label in checks:
        actual = ref_ungapped[pos - 1]
        if actual != expected:
            raise RuntimeError(f"Anchor check failed in reference for {label}: expected {expected}, found {actual}")

    if ref_ungapped[271:275] != "PEWY":
        raise RuntimeError(
            f"Anchor check failed in reference for PEWY (272-275): found {ref_ungapped[271:275]!r}"
        )

    # 2. Verify flanking motif context and alignment conservation across sequences
    c129 = ref_to_col[129]
    c137 = ref_to_col[137]
    c143 = ref_to_col[143]
    c272 = ref_to_col[272]
    c275 = ref_to_col[275]

    def col_residues(col_1based: int) -> list[str]:
        return [str(rec.seq)[col_1based - 1] for rec in alignment]

    # Check flanking context around 129-143: YVLPYGQMSLW (ref 132-142) and PEWY (272-275)
    print("\n=== CONSERVED ANCHOR VERIFICATION ===")
    anchor_specs = [
        ("F129 site", 129, c129, "F", 0.80),
        ("Flanking G131 (GYVLPY)", 131, ref_to_col[131], "G", 0.90),
        ("Flanking Y132 (GYVLPY)", 132, ref_to_col[132], "Y", 0.90),
        ("Flanking V133 (GYVLPY)", 133, ref_to_col[133], "V", 0.90),
        ("Flanking L134 (GYVLPY)", 134, ref_to_col[134], "L", 0.90),
        ("Flanking P135 (GYVLPY)", 135, ref_to_col[135], "P", 0.90),
        ("Flanking Y136 (GYVLPY)", 136, ref_to_col[136], "Y", 0.90),
        ("G137 in GQMSLW", 137, c137, "G", 0.90),
        ("Flanking Q138 (GQMSLW)", 138, ref_to_col[138], "Q", 0.90),
        ("Flanking M139 (GQMSLW)", 139, ref_to_col[139], "M", 0.90),
        ("Flanking S140 (GQMSLW)", 140, ref_to_col[140], "S", 0.90),
        ("Flanking L141 (GQMSLW)", 141, ref_to_col[141], "L", 0.90),
        ("Flanking W142 (GQMSLW)", 142, ref_to_col[142], "W", 0.90),
        ("G143 site", 143, c143, "G", 0.80),
        ("PEWY_P272", 272, c272, "P", 0.85),
        ("PEWY_E273", 273, ref_to_col[273], "E", 0.85),
        ("PEWY_W274", 274, ref_to_col[274], "W", 0.90),
        ("PEWY_Y275", 275, c275, "Y", 0.90),
    ]

    for label, ref_pos, col_idx, expected_aa, min_frac in anchor_specs:
        residues = col_residues(col_idx)
        non_gap = [r for r in residues if r != "-"]
        match_frac = sum(1 for r in residues if r == expected_aa) / n_seqs
        non_gap_match = sum(1 for r in non_gap if r == expected_aa) / len(non_gap) if non_gap else 0.0
        counts_str = ", ".join(f"{aa}:{cnt}" for aa, cnt in Counter(residues).most_common())
        print(
            f"  [ANCHOR OK] {label:28s} | ref_pos={ref_pos:3d} | aln_col={col_idx:3d} "
            f"| {expected_aa} match={match_frac:.1%} (non-gap {non_gap_match:.1%}) | dist=[{counts_str}]"
        )
        if non_gap_match < min_frac:
            raise RuntimeError(
                f"Alignment anchor check failed at {label} (col {col_idx}): "
                f"non-gap match {non_gap_match:.1%} < {min_frac:.1%}"
            )

    # Print multi-residue motif blocks for unambiguous audit
    ref_seq_aln = str(ref_rec.seq)
    print(f"  Ref Qo window (126-148, cols {ref_to_col[126]}-{ref_to_col[148]}): "
          f"{ref_seq_aln[ref_to_col[126]-1 : ref_to_col[148]]}")
    print(f"  Ref PEWY window (269-278, cols {ref_to_col[269]}-{ref_to_col[278]}): "
          f"{ref_seq_aln[ref_to_col[269]-1 : ref_to_col[278]]}\n")


def screen_isolates(
    alignment: MultipleSeqAlignment,
    meta_df: pd.DataFrame,
    ref_to_col: dict[int, int],
) -> list[dict[str, Any]]:
    """Screen every aligned isolate at canonical CYTB Qo positions 129, 137, and 143."""
    meta_lookup = meta_df.set_index("accession").to_dict(orient="index")
    c129, c137, c143 = ref_to_col[129], ref_to_col[137], ref_to_col[143]

    rows: list[dict[str, Any]] = []
    for rec in alignment:
        acc = _acc_from_record_id(rec.id)
        meta = meta_lookup[acc]
        seq = str(rec.seq)

        def ctx(col_1based: int) -> str:
            start = max(0, col_1based - 1 - 3)
            end = min(len(seq), col_1based - 1 + 4)
            return seq[start:end]

        r129 = seq[c129 - 1]
        r137 = seq[c137 - 1]
        r143 = seq[c143 - 1]

        site_statuses: dict[int, str] = {}
        variants_found: list[str] = []
        gaps_found: list[str] = []

        for site, res in ((129, r129), (137, r137), (143, r143)):
            defn = SITE_DEFINITIONS[site]
            if res == "-":
                site_statuses[site] = "Gap/Not covered"
                gaps_found.append(str(site))
            elif res == defn["wt"]:
                site_statuses[site] = "Wild-type"
            elif res in defn["known_resistant"]:
                mut_label = defn["known_resistant"][res]
                site_statuses[site] = f"Resistance-associated variant ({mut_label})"
                variants_found.append(mut_label)
            else:
                mut_label = f"{defn['wt']}{site}{res}"
                site_statuses[site] = f"Resistance-associated/Other variant ({mut_label})"
                variants_found.append(mut_label)

        if gaps_found and not variants_found:
            overall = "Gap/Not covered"
            cov_flag = f"Partial coverage (gap at {', '.join(gaps_found)})"
        elif variants_found:
            overall = f"Resistance-associated variant ({'; '.join(variants_found)})"
            if gaps_found:
                cov_flag = f"Partial coverage (gap at {', '.join(gaps_found)})"
            elif meta["is_partial"]:
                cov_flag = "Full Qo site coverage (partial protein)"
            else:
                cov_flag = "Full Qo site coverage"
        else:
            overall = "Wild-type"
            cov_flag = "Full Qo site coverage (partial protein)" if meta["is_partial"] else "Full Qo site coverage"

        rows.append(
            {
                "accession": acc,
                "species": meta["species"],
                "isolate": meta["isolate_or_strain"],
                "res_129": r129,
                "res_137": r137,
                "res_143": r143,
                "context_129": ctx(c129),
                "context_137": ctx(c137),
                "context_143": ctx(c143),
                "site_129_status": site_statuses[129],
                "site_137_status": site_statuses[137],
                "site_143_status": site_statuses[143],
                "classification": overall,
                "coverage_flag": cov_flag,
            }
        )
    return rows


def compute_shannon_entropy(
    alignment: MultipleSeqAlignment,
    ref_map_rows: list[dict[str, Any]],
) -> pd.DataFrame:
    """Compute per-column Shannon entropy (base 2), skipping >30% gap columns, with sliding window=9."""
    n_seqs = len(alignment)
    aln_len = alignment.get_alignment_length()
    records_str = [str(rec.seq) for rec in alignment]

    rows: list[dict[str, Any]] = []
    for col_idx in range(aln_len):
        col_chars = [s[col_idx] for s in records_str]
        n_gaps = sum(1 for c in col_chars if c == "-")
        gap_frac = n_gaps / n_seqs
        skipped = gap_frac > ENTROPY_MAX_GAP_FRACTION

        if skipped:
            entropy = np.nan
        else:
            non_gap = [c for c in col_chars if c != "-"]
            counts = Counter(non_gap)
            total = len(non_gap)
            entropy = -sum((cnt / total) * math.log2(cnt / total) for cnt in counts.values() if cnt > 0)
            # Normalize -0.0
            if abs(entropy) < 1e-12:
                entropy = 0.0

        ref_info = ref_map_rows[col_idx]
        rows.append(
            {
                "alignment_col": col_idx + 1,
                "reference_pos": ref_info["reference_pos"],
                "reference_aa": ref_info["reference_aa"],
                "gap_fraction": round(gap_frac, 4),
                "skipped_high_gap": skipped,
                "shannon_entropy": round(entropy, 6) if not np.isnan(entropy) else np.nan,
            }
        )

    df = pd.DataFrame(rows)
    # Centered sliding window (default=9) computed over valid (<=30% gap) columns;
    # keep NaN on skipped columns so gaps are respected honestly.
    rolling_vals = df["shannon_entropy"].rolling(
        window=ENTROPY_WINDOW_SIZE, center=True, min_periods=1
    ).mean()
    df["sliding_mean_w9"] = np.where(df["skipped_high_gap"], np.nan, rolling_vals.round(6))
    return df


def build_rooted_nj_tree(
    alignment: MultipleSeqAlignment,
    meta_df: pd.DataFrame,
    n_replicates: int = BOOTSTRAP_REPLICATES,
) -> Phylo.BaseTree.Tree:
    """Build BLOSUM62 Neighbor-Joining tree rooted on Puccinia triticina with bootstrap support."""
    # Rename alignment records cleanly to accession IDs for unambiguous Newick tips
    clean_records = [
        SeqRecord(rec.seq, id=_acc_from_record_id(rec.id), description="") for rec in alignment
    ]
    clean_aln = MultipleSeqAlignment(clean_records)

    outgroup_accs = meta_df.loc[meta_df["species"] == OUTGROUP_SPECIES, "accession"].tolist()
    if not outgroup_accs:
        raise RuntimeError(f"Outgroup species '{OUTGROUP_SPECIES}' not found in metadata.")

    calculator = DistanceCalculator("blosum62", skip_letters="-*X")
    constructor = DistanceTreeConstructor(calculator, "nj")

    base_tree = constructor.build_tree(clean_aln)
    base_tree.root_with_outgroup(*outgroup_accs)

    random.seed(RANDOM_SEED)
    logger.info("Running %d bootstrap replicates (seed=%d)...", n_replicates, RANDOM_SEED)
    rooted_bootstraps: list[Phylo.BaseTree.Tree] = []
    for boot_tree in Consensus.bootstrap_trees(clean_aln, n_replicates, constructor):
        try:
            boot_tree.root_with_outgroup(*outgroup_accs)
        except Exception:  # noqa: BLE001
            # Fallback if a replicate places root inside outgroup
            boot_tree.root_with_outgroup(outgroup_accs[0])
        rooted_bootstraps.append(boot_tree)

    supported_tree = Consensus.get_support(base_tree, rooted_bootstraps, len_trees=len(rooted_bootstraps))

    # Clean internal node names ("Inner*") and clamp tiny negative NJ branch lengths
    for clade in supported_tree.find_clades():
        if not clade.is_terminal():
            clade.name = None
        if clade.branch_length is None or clade.branch_length < 0.0:
            clade.branch_length = 0.0

    return supported_tree


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not RAW_FASTA.exists() or not METADATA_CSV.exists():
        raise FileNotFoundError("Phase 1 outputs missing. Run scripts/01_fetch_cytb.py first.")

    meta_df = pd.read_csv(METADATA_CSV, keep_default_na=False)
    meta_df["is_partial"] = meta_df["is_partial"].astype(str).str.lower() == "true"

    aligner_desc = run_alignment(RAW_FASTA, ALIGNED_FASTA)
    alignment = AlignIO.read(ALIGNED_FASTA, "fasta")
    n_seqs = len(alignment)
    aln_len = alignment.get_alignment_length()
    total_chars = n_seqs * aln_len
    total_gaps = sum(str(rec.seq).count("-") for rec in alignment)
    gap_fraction = total_gaps / total_chars if total_chars else 0.0

    logger.info(
        "Aligned %d sequences (length=%d aa, gap_fraction=%.4f) using %s",
        n_seqs,
        aln_len,
        gap_fraction,
        aligner_desc,
    )

    ref_rec = select_reference_record(alignment, meta_df)
    ref_acc = _acc_from_record_id(ref_rec.id)
    logger.info("Using canonical reference sequence: %s", ref_rec.id)

    ref_map_rows, ref_to_col = build_reference_position_map(ref_rec)
    pd.DataFrame(ref_map_rows).to_csv(REF_MAP_CSV, index=False)

    verify_anchors(alignment, ref_rec, ref_to_col)

    screening_rows = screen_isolates(alignment, meta_df, ref_to_col)
    screening_df = pd.DataFrame(screening_rows)
    screening_df.to_csv(SCREENING_CSV, index=False)
    logger.info("Saved resistance screening report to %s", SCREENING_CSV)

    entropy_df = compute_shannon_entropy(alignment, ref_map_rows)
    entropy_df.to_csv(ENTROPY_CSV, index=False)
    logger.info("Saved Shannon entropy profile to %s", ENTROPY_CSV)

    tree = build_rooted_nj_tree(alignment, meta_df, n_replicates=BOOTSTRAP_REPLICATES)
    Phylo.write(tree, TREE_NWK, "newick", format_confidence="%1.0f")
    logger.info("Saved rooted NJ tree (%d bootstrap replicates) to %s", BOOTSTRAP_REPLICATES, TREE_NWK)

    summary_lines = [
        f"Aligner: {aligner_desc}",
        f"Sequences aligned: {n_seqs}",
        f"Alignment length (columns): {aln_len}",
        f"Total gap characters: {total_gaps} / {total_chars}",
        f"Overall gap fraction: {gap_fraction:.6f}",
        f"Canonical reference accession: {ref_acc}",
        f"Site 129 alignment column: {ref_to_col[129]}",
        f"Site 137 alignment column: {ref_to_col[137]}",
        f"Site 143 alignment column: {ref_to_col[143]}",
        f"PEWY motif alignment columns: {ref_to_col[272]}-{ref_to_col[275]}",
        f"Entropy valid columns (gap <= {ENTROPY_MAX_GAP_FRACTION:.0%}): "
        f"{int((~entropy_df['skipped_high_gap']).sum())} / {aln_len}",
        f"Tree method: BLOSUM62 Neighbor-Joining, {BOOTSTRAP_REPLICATES} bootstrap replicates, "
        f"rooted on {OUTGROUP_SPECIES}",
    ]
    ALIGNMENT_SUMMARY_TXT.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
