"""Phase 1: Fetch and filter mitochondrial Cytochrome b (CYTB) protein sequences from NCBI.

Author: Vishal Prasad (B.Sc. Life Sciences, Dyal Singh College, University of Delhi)
"""

from __future__ import annotations

import csv
import io
import logging
import os
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import Bio
from Bio import Entrez, SeqIO
from Bio.SeqUtils.ProtParam import ProteinAnalysis

ENTREZ_EMAIL = "vp6345980@gmail.com"
MIN_REQUEST_INTERVAL = 0.35  # <= 3 requests/sec per NCBI guidelines
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# Canonical target species with NCBI organism synonyms
SPECIES_CONFIG: list[dict[str, Any]] = [
    {
        "species": "Magnaporthe oryzae",
        "synonyms": ["Magnaporthe oryzae", "Pyricularia oryzae"],
        "role": "Ascomycete (rice/wheat blast)",
    },
    {
        "species": "Zymoseptoria tritici",
        "synonyms": ["Zymoseptoria tritici", "Mycosphaerella graminicola"],
        "role": "Ascomycete (Septoria tritici blotch)",
    },
    {
        "species": "Fusarium graminearum",
        "synonyms": ["Fusarium graminearum", "Gibberella zeae"],
        "role": "Ascomycete (Fusarium head blight)",
    },
    {
        "species": "Puccinia triticina",
        "synonyms": ["Puccinia triticina"],
        "role": "Basidiomycete outgroup (wheat leaf rust)",
    },
]

EXCLUSION_KEYWORDS = (
    "hypothetical",
    "putative uncharacterized",
    "uncharacterized",
    "unnamed protein",
    "endonuclease",
    "laglidadg",
    "giy",
    "unknown",
    "activator",
    "cbs2",
    "cbp",
    "assembly factor",
    "succinate dehydrogenase",
    "sdh3",
    "sdh4",
    "cytochrome b5",
    "b561",
    "cytochrome c1",
    "rieske",
    "iron-sulfur",
    "cobalamin",
    "fragment",
)

TARGET_PER_SPECIES = 7
PREFERRED_MIN_LEN = 350
PREFERRED_MAX_LEN = 420
FALLBACK_MIN_LEN = 200
MAX_TOTAL = 28
MIN_TOTAL = 20

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


class RateLimitedEntrez:
    """Rate-limited NCBI Entrez client with exponential backoff retries."""

    def __init__(self, email: str, min_interval: float = MIN_REQUEST_INTERVAL, max_retries: int = 5) -> None:
        Entrez.email = email
        self.min_interval = min_interval
        self.max_retries = max_retries
        self._last_call = 0.0

    def _wait(self) -> None:
        elapsed = time.monotonic() - self._last_call
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last_call = time.monotonic()

    def _call_with_retry(self, func, *args, **kwargs):
        delay = 1.0
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            self._wait()
            try:
                handle = func(*args, **kwargs)
                return handle
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                logger.warning(
                    "NCBI call %s failed (attempt %d/%d): %s",
                    func.__name__,
                    attempt,
                    self.max_retries,
                    exc,
                )
                if attempt < self.max_retries:
                    time.sleep(delay)
                    delay *= 2.0
        raise RuntimeError(f"NCBI Entrez call {func.__name__} failed after {self.max_retries} retries") from last_exc

    def esearch(self, db: str, term: str, retmax: int = 500) -> dict[str, Any]:
        with self._call_with_retry(Entrez.esearch, db=db, term=term, retmax=retmax) as handle:
            return Entrez.read(handle)

    def esummary(self, db: str, id_list: list[str]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for i in range(0, len(id_list), 100):
            batch = ",".join(id_list[i : i + 100])
            with self._call_with_retry(Entrez.esummary, db=db, id=batch) as handle:
                results.extend(Entrez.read(handle))
        return results

    def efetch_genbank(self, id_list: list[str]) -> list[SeqIO.SeqRecord]:
        records: list[SeqIO.SeqRecord] = []
        for i in range(0, len(id_list), 50):
            batch = ",".join(id_list[i : i + 50])
            with self._call_with_retry(Entrez.efetch, db="protein", id=batch, rettype="gb", retmode="text") as handle:
                text = handle.read()
            records.extend(list(SeqIO.parse(io.StringIO(text), "genbank")))
        return records


def build_species_query(synonyms: list[str]) -> str:
    """Build an NCBI Entrez protein query covering species synonyms and CYTB aliases."""
    org_clause = " OR ".join(f'"{name}"[Organism]' for name in synonyms)
    prot_clause = (
        '"cytochrome b"[Title] OR "apocytochrome b"[Title] '
        'OR "Complex III subunit 3"[Title] '
        'OR "ubiquinol cytochrome c oxidoreductase apocytochrome b"[Title] '
        "OR cob[Gene Name] OR cytb[Gene Name] OR CYTB[Gene Name]"
    )
    return f"({org_clause}) AND ({prot_clause})"


def _first_qualifier(qualifiers: dict[str, list[str]], keys: tuple[str, ...]) -> str:
    for key in keys:
        vals = qualifiers.get(key)
        if vals:
            val = str(vals[0]).strip()
            if val:
                return val
    return "NA"


def _is_true_cytb(record: SeqIO.SeqRecord) -> tuple[bool, str]:
    """Validate product annotation, exclusion terms, and mitochondrial source."""
    desc_lower = record.description.lower()

    # Collect CDS / Protein product names
    products: list[str] = []
    for feat in record.features:
        if feat.type in ("Protein", "CDS"):
            for key in ("product", "name", "gene"):
                if key in feat.qualifiers:
                    products.extend(str(v).lower() for v in feat.qualifiers[key])

    combined_text = " | ".join([desc_lower, *products])

    for kw in EXCLUSION_KEYWORDS:
        if kw in combined_text:
            return False, f"excluded_keyword:{kw}"

    # Exclude non-CYTB reductases while allowing ubiquinol-cytochrome c oxidoreductase
    if "reductase" in combined_text and "oxidoreductase" not in combined_text:
        return False, "excluded_keyword:reductase"

    # Must explicitly represent cytochrome b / apocytochrome b
    if not ("cytochrome b" in combined_text or "apocytochrome b" in combined_text):
        return False, "not_cytochrome_b_product"

    # Verify mitochondrial source from GenBank feature qualifiers or annotations
    source_feats = [f for f in record.features if f.type == "source"]
    organelles: list[str] = []
    for sf in source_feats:
        organelles.extend(str(v).lower() for v in sf.qualifiers.get("organelle", []))

    has_mito = (
        any("mitochondr" in org for org in organelles)
        or "mitochondr" in desc_lower
        or "mitochondr" in " ".join(str(k).lower() for k in record.annotations.get("keywords", []))
    )
    if not has_mito:
        return False, "non_mitochondrial_source"

    return True, "ok"


def _detect_qo_context(seq: str) -> tuple[bool, bool, str]:
    """Check presence of conserved Qo pocket anchors (129-143 and ~270 PEWY/WY) and variant status."""
    # Conserved Qo region around G137: YVLPYGQMSL (allow minor natural variation)
    m_qo = re.search(r"([A-Z])[LMIV]GYVLPYG[QR]M[ST]LW([A-Z])", seq)
    if not m_qo:
        # Slightly looser pattern around GQMSL
        m_qo = re.search(r"([A-Z]).{7}G[QR]M[ST]LW([A-Z])", seq)
    if not m_qo:
        return False, False, "missing_qo_129_143"

    f129_res = m_qo.group(1)
    g143_res = m_qo.group(2)
    # Check G137 explicitly from the matched G[QR]M[ST]LW motif
    sub = m_qo.group(0)
    # In motif X........GQMSLWY, G137 is at index -7 from end
    g137_res = sub[-7]

    has_pewy = ("PEWY" in seq) or ("WYLLPFY" in seq)
    if not has_pewy:
        return False, False, "missing_pewy_270"

    is_variant = (f129_res != "F") or (g137_res != "G") or (g143_res != "G")
    summary = f"F129={f129_res},G137={g137_res},G143={g143_res}"
    return True, is_variant, summary


def _extract_metadata(record: SeqIO.SeqRecord, canonical_species: str, retrieved_on: str) -> dict[str, Any]:
    """Extract clean metadata and ProtParam descriptors for a validated CYTB record."""
    source_feats = [f for f in record.features if f.type == "source"]
    quals = source_feats[0].qualifiers if source_feats else {}

    isolate = _first_qualifier(quals, ("isolate", "strain"))
    host = _first_qualifier(quals, ("host",))
    country = _first_qualifier(quals, ("geo_loc_name", "country"))

    seq_str = str(record.seq).upper().rstrip("*")
    pa = ProteinAnalysis(seq_str)

    refs = record.annotations.get("references", [])
    sub_author = refs[0].authors.split(",")[0].strip() if refs and refs[0].authors else "NA"
    sub_title = refs[0].title.strip() if refs and refs[0].title else "NA"

    seq_ver = str(record.annotations.get("sequence_version", ""))
    if not seq_ver and "." in record.id:
        seq_ver = record.id.split(".", 1)[1]
    if not seq_ver:
        seq_ver = "NA"

    desc_lower = record.description.lower()
    is_partial = ("partial" in desc_lower) or (len(seq_str) < PREFERRED_MIN_LEN)

    covers_qo, has_variant, qo_summary = _detect_qo_context(seq_str)

    return {
        "accession": record.id,
        "version": seq_ver,
        "species": canonical_species,
        "ncbi_organism": record.annotations.get("organism", canonical_species),
        "isolate_or_strain": isolate,
        "host": host,
        "country": country,
        "length_aa": len(seq_str),
        "mol_weight": round(pa.molecular_weight(), 2),
        "pI": round(pa.isoelectric_point(), 2),
        "GRAVY": round(pa.gravy(), 4),
        "aromaticity": round(pa.aromaticity(), 4),
        "instability_index": round(pa.instability_index(), 2),
        "is_partial": bool(is_partial),
        "retrieved_on": retrieved_on,
        "sequence": seq_str,
        "submission_key": f"{sub_author}|{sub_title[:50]}",
        "is_refseq": record.id.startswith(("YP_", "NP_", "XP_")),
        "covers_qo": covers_qo,
        "has_variant": has_variant,
        "qo_summary": qo_summary,
        "description": record.description,
    }


def _metadata_richness(rec: dict[str, Any]) -> int:
    return sum(1 for k in ("isolate_or_strain", "host", "country") if rec[k] != "NA")


def select_diverse_records(candidates: list[dict[str, Any]], cap: int = TARGET_PER_SPECIES) -> list[dict[str, Any]]:
    """Select non-redundant, metadata-rich records spread across submissions and isolates."""
    if len(candidates) <= cap:
        return sorted(candidates, key=lambda r: (not r["has_variant"], r["is_partial"], r["accession"]))

    # Rank candidates: natural resistance variants first, then full-length (350-420 & not partial),
    # then unique sequences/submissions/isolates/countries, then metadata richness.
    def base_priority(r: dict[str, Any]) -> tuple:
        in_pref_len = PREFERRED_MIN_LEN <= r["length_aa"] <= PREFERRED_MAX_LEN
        return (
            0 if r["has_variant"] else 1,
            0 if (not r["is_partial"] and in_pref_len) else (1 if in_pref_len else 2),
            -_metadata_richness(r),
            0 if r["is_refseq"] else 1,
            r["accession"],
        )

    ordered = sorted(candidates, key=base_priority)

    selected: list[dict[str, Any]] = []
    used_acc: set[str] = set()
    used_seq: set[str] = set()
    used_sub: set[str] = set()
    used_country: set[str] = set()
    used_iso: set[str] = set()

    def add_record(r: dict[str, Any]) -> None:
        selected.append(r)
        used_acc.add(r["accession"])
        used_seq.add(r["sequence"])
        used_sub.add(r["submission_key"])
        if r["country"] != "NA":
            used_country.add(r["country"])
        if r["isolate_or_strain"] != "NA":
            used_iso.add(r["isolate_or_strain"])

    # Pass 1: mandatory natural resistance-associated variants (if any exist)
    for r in ordered:
        if len(selected) >= cap:
            break
        if r["has_variant"] and r["accession"] not in used_acc:
            add_record(r)

    # Pass 2: unique sequences from distinct submissions
    for r in ordered:
        if len(selected) >= cap:
            break
        if r["accession"] in used_acc:
            continue
        if r["sequence"] not in used_seq and r["submission_key"] not in used_sub:
            add_record(r)

    # Pass 3: remaining unique sequences (even if same submission, e.g., different WAI isolates/lengths)
    for r in ordered:
        if len(selected) >= cap:
            break
        if r["accession"] in used_acc:
            continue
        if r["sequence"] not in used_seq:
            add_record(r)

    # Pass 4a: spread across distinct submissions first (even when sequence is identical)
    for r in ordered:
        if len(selected) >= cap:
            break
        if r["accession"] in used_acc:
            continue
        if r["submission_key"] not in used_sub:
            add_record(r)

    # Pass 4b: spread across distinct countries, then distinct isolates/strains
    for r in ordered:
        if len(selected) >= cap:
            break
        if r["accession"] in used_acc:
            continue
        if r["country"] != "NA" and r["country"] not in used_country:
            add_record(r)

    for r in ordered:
        if len(selected) >= cap:
            break
        if r["accession"] in used_acc:
            continue
        if r["isolate_or_strain"] != "NA" and r["isolate_or_strain"] not in used_iso:
            add_record(r)

    # Pass 5: fill up to cap if still needed
    for r in ordered:
        if len(selected) >= cap:
            break
        if r["accession"] not in used_acc:
            add_record(r)

    return selected


def sanitize_fasta_token(value: str) -> str:
    """Make a FASTA header field safe without whitespace or pipe collisions."""
    cleaned = re.sub(r"\s+", "_", value.strip())
    cleaned = cleaned.replace("|", "_").replace(":", "_").replace(";", "_")
    return cleaned or "NA"


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    retrieved_on = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    client = RateLimitedEntrez(email=ENTREZ_EMAIL)

    log_lines: list[str] = [
        f"CYTB Fetch Log - {datetime.now(timezone.utc).isoformat()}",
        f"Biopython version: {Bio.__version__}",
        f"Entrez email: {ENTREZ_EMAIL}",
        f"Preferred length: {PREFERRED_MIN_LEN}-{PREFERRED_MAX_LEN} aa; fallback minimum: {FALLBACK_MIN_LEN} aa",
        "",
    ]

    all_selected: list[dict[str, Any]] = []

    for sp_cfg in SPECIES_CONFIG:
        sp_name = sp_cfg["species"]
        query = build_species_query(sp_cfg["synonyms"])
        logger.info("Querying NCBI for %s...", sp_name)

        search_res = client.esearch(db="protein", term=query, retmax=500)
        total_count = int(search_res["Count"])
        id_list = list(search_res["IdList"])

        summaries = client.esummary(db="protein", id_list=id_list) if id_list else []

        # Pre-filter summaries by obvious exclusion keywords and length < 200 to avoid unnecessary efetch
        # while tracking exact drop counts!
        drop_counts: dict[str, int] = defaultdict(int)
        candidate_ids_for_gb: list[str] = []

        for doc in summaries:
            acc = str(doc.get("AccessionVersion", ""))
            title = str(doc.get("Title", ""))
            length = int(doc.get("Length", 0))
            tl = title.lower()

            # Check exclusion keywords
            matched_kw = None
            for kw in EXCLUSION_KEYWORDS:
                # Allow "partial" in title at prefilter stage if length >= FALLBACK_MIN_LEN
                if kw == "fragment":
                    if "fragment" in tl:
                        matched_kw = kw
                        break
                elif kw in tl:
                    matched_kw = kw
                    break
            if matched_kw:
                drop_counts[f"title_{matched_kw}"] += 1
                continue
            if "reductase" in tl and "oxidoreductase" not in tl:
                drop_counts["title_reductase"] += 1
                continue
            if length < FALLBACK_MIN_LEN:
                drop_counts[f"length_below_{FALLBACK_MIN_LEN}"] += 1
                continue
            if length > PREFERRED_MAX_LEN:
                drop_counts[f"length_above_{PREFERRED_MAX_LEN}"] += 1
                continue
            candidate_ids_for_gb.append(acc)

        gb_records = client.efetch_genbank(candidate_ids_for_gb) if candidate_ids_for_gb else []

        valid_candidates: list[dict[str, Any]] = []
        seen_accessions: set[str] = set()

        for rec in gb_records:
            if rec.id in seen_accessions:
                drop_counts["duplicate_accession"] += 1
                continue
            seen_accessions.add(rec.id)

            ok_prod, reason = _is_true_cytb(rec)
            if not ok_prod:
                drop_counts[reason] += 1
                continue

            seq_str = str(rec.seq).upper().rstrip("*")
            if not seq_str or not set(seq_str).issubset(STANDARD_AA):
                drop_counts["non_standard_amino_acids"] += 1
                continue

            if not (FALLBACK_MIN_LEN <= len(seq_str) <= PREFERRED_MAX_LEN):
                drop_counts["length_out_of_range"] += 1
                continue

            meta = _extract_metadata(rec, sp_name, retrieved_on)
            if not meta["covers_qo"]:
                drop_counts["missing_qo_or_pewy_region"] += 1
                continue

            valid_candidates.append(meta)

        # Prefer full-length (350-420 and non-partial) when >= 4 exist; include fallback partials when needed
        full_length = [
            r for r in valid_candidates if not r["is_partial"] and PREFERRED_MIN_LEN <= r["length_aa"] <= PREFERRED_MAX_LEN
        ]
        if len(full_length) >= 4:
            # Allow high-quality partials >=350 (e.g. missing only terminal codons) only if needed for diversity/variants
            pool = valid_candidates
        else:
            pool = valid_candidates

        selected = select_diverse_records(pool, cap=TARGET_PER_SPECIES)
        all_selected.extend(selected)

        n_variants = sum(1 for r in selected if r["has_variant"])
        n_variants_pool = sum(1 for r in valid_candidates if r["has_variant"])
        n_partial = sum(1 for r in selected if r["is_partial"])

        log_lines.extend(
            [
                f"=== {sp_name} ({sp_cfg['role']}) ===",
                f"Query: {query}",
                f"NCBI total hits: {total_count} (fetched IDs: {len(id_list)})",
                f"Passed pre-filter for GenPept fetch: {len(candidate_ids_for_gb)}",
                f"Validated >= {FALLBACK_MIN_LEN} aa CYTB covering Qo + PEWY: {len(valid_candidates)} "
                f"(full-length non-partial 350-420 aa: {len(full_length)})",
                f"Resistance-associated variants found (>= {FALLBACK_MIN_LEN} aa pool): {n_variants_pool}; "
                f"included in selection: {n_variants}",
                f"Selected for final dataset: {len(selected)} (partial/truncated: {n_partial})",
                "Dropped counts by filter:",
            ]
        )
        for k, v in sorted(drop_counts.items()):
            log_lines.append(f"  - {k}: {v}")
        if not drop_counts:
            log_lines.append("  - (none)")
        log_lines.append("Selected accessions: " + ", ".join(r["accession"] for r in selected))
        log_lines.append("")

        logger.info(
            "%s: selected %d/%d valid candidates (%d partial, %d variant)",
            sp_name,
            len(selected),
            len(valid_candidates),
            n_partial,
            n_variants,
        )

    # Validate global total
    if not (MIN_TOTAL <= len(all_selected) <= MAX_TOTAL):
        logger.warning(
            "Total selected sequences = %d (expected %d-%d).",
            len(all_selected),
            MIN_TOTAL,
            MAX_TOTAL,
        )

    # Write raw FASTA
    fasta_path = DATA_DIR / "raw_cytb_proteins.fasta"
    with fasta_path.open("w", encoding="utf-8") as fh:
        for r in all_selected:
            header = "|".join(
                [
                    r["accession"],
                    sanitize_fasta_token(r["species"]),
                    sanitize_fasta_token(r["isolate_or_strain"]),
                ]
            )
            fh.write(f">{header}\n")
            seq = r["sequence"]
            for i in range(0, len(seq), 80):
                fh.write(seq[i : i + 80] + "\n")

    # Write protein metadata CSV
    csv_path = DATA_DIR / "protein_metadata.csv"
    fieldnames = [
        "accession",
        "version",
        "species",
        "isolate_or_strain",
        "host",
        "country",
        "length_aa",
        "mol_weight",
        "pI",
        "GRAVY",
        "aromaticity",
        "instability_index",
        "is_partial",
        "retrieved_on",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_selected:
            writer.writerow({k: r[k] for k in fieldnames})

    # Write fetch log
    log_lines.extend(
        [
            "=== SUMMARY ===",
            f"Total sequences written: {len(all_selected)}",
            "Per-species counts: "
            + ", ".join(
                f"{sp['species']}={sum(1 for r in all_selected if r['species'] == sp['species'])}"
                for sp in SPECIES_CONFIG
            ),
            f"Output FASTA: {fasta_path.relative_to(PROJECT_ROOT)}",
            f"Output metadata CSV: {csv_path.relative_to(PROJECT_ROOT)}",
        ]
    )
    log_path = DATA_DIR / "fetch_log.txt"
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    logger.info("Wrote %s, %s, and %s", fasta_path, csv_path, log_path)


if __name__ == "__main__":
    main()
