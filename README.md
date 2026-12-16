# fungicide-resistance-cytb-profiler

A reproducible Python bioinformatics pipeline for screening QoI (quinone outside inhibitor / strobilurin) target-site mutations, sequence conservation, phylogeny, and physicochemical protein properties in fungal mitochondrial cytochrome b (CYTB).

All sequence data come directly from real NCBI Protein records retrieved via Biopython Entrez.

## Overview

Point mutations in mitochondrial cytochrome b (especially at canonical positions F129, G137, and G143 in the Qo ubiquinol oxidation pocket) reduce the binding of QoI fungicides in plant pathogenic fungi. This project compares 22 validated fungal CYTB protein sequences across four major cereal pathogens:

- *Magnaporthe oryzae* (rice and wheat blast, 4 sequences)
- *Zymoseptoria tritici* (Septoria tritici blotch, 7 sequences)
- *Fusarium graminearum* (Fusarium head blight, 7 sequences)
- *Puccinia triticina* (wheat leaf rust, Basidiomycete outgroup, 4 sequences)

## Pipeline Architecture

1. **Phase 1: NCBI Fetch and Curation (`scripts/01_fetch_cytb.py`)**
   - Queries NCBI Protein (`esearch`, `esummary`, `efetch`) with rate-limited retries.
   - Excludes non-CYTB hits (intron endonucleases, succinate dehydrogenase subunits, cytochrome b5, assembly factors, hypothetical proteins, and non-mitochondrial entries).
   - Verifies coverage across the Qo pocket (129 to 143) and the downstream PEWY motif (~272 to 275).
   - Computes Biopython `ProteinAnalysis` (ProtParam) descriptors and saves `data/raw_cytb_proteins.fasta`, `data/protein_metadata.csv`, and `data/fetch_log.txt`.

2. **Phase 2: Alignment, Anchor Verification, Screening, Entropy, and Phylogeny (`scripts/02_align_and_screen.py`)**
   - Aligns the 22 CYTB proteins with local MAFFT v7.526 (with fallback support for MUSCLE, Clustal Omega, EMBL-EBI REST MAFFT, or Biopython pairwise alignment).
   - Anchors sequence coordinates to the canonical *Zymoseptoria tritici* reference sequence (`AAP81933.1`) and verifies conserved flanking motifs (`GYVLPY` at 131-136, `GQMSLW` at 137-142, and `PEWY` at 272-275).
   - Screens residues at positions 129, 137, and 143 into `results/target_site_screening.csv`.
   - Computes per-column base-2 Shannon entropy (skipping columns with >30% gaps) and a centered 9-column sliding mean into `results/site_entropy.csv`.
   - Builds a 500-replicate bootstrap BLOSUM62 Neighbor-Joining tree rooted on *Puccinia triticina* into `results/cytb_phylogeny.nwk`.

3. **Phase 3: ProtParam PCA and Figures (`scripts/03_ml_and_plots.py`)**
   - Standardizes the four length-independent ProtParam descriptors (`pI`, `GRAVY`, `aromaticity`, `instability_index`) and runs Principal Component Analysis (`results/protparam_pca_scores.csv`, `results/protparam_pca_loadings.csv`, `results/protparam_pca_variance.csv`).
   - Generates four figures at 300 DPI:
     - `results/target_site_screening.png`
     - `results/shannon_entropy_profile.png`
     - `results/cytb_phylogeny.png`
     - `results/protparam_pca.png`

## Key Results

- **Multiple Sequence Alignment**: 22 sequences aligned across 394 columns with an overall gap fraction of 0.0579 (502 of 8,668 cells). Canonical reference `AAP81933.1` maps positions 129, 137, 143, and PEWY (272-275) directly to alignment columns 129, 137, 143, and 272-275.
- **Target-Site Screening (`results/target_site_screening.csv`)**: 21 of 22 isolates carry wild-type residues (`F129`, `G137`, `G143`). One *Magnaporthe oryzae* isolate (`YDX54177.1`, isolate `T22.2`) carries the canonical `G143A` resistance-associated substitution (`SLWAATV`).
- **Shannon Entropy (`results/site_entropy.csv`)**: Out of 376 valid columns (gap fraction <= 30%), 226 columns (60.1%) are strictly conserved (`H = 0.0` bits), with a mean entropy of 0.358 bits. Both `F129` and `G137`, along with the flanking `GYVLPYGQMSLW` block, show `0.0` bits of entropy, while `G143` shows `0.267` bits due to the single `G143A` variant.
- **Phylogeny (`results/cytb_phylogeny.nwk`)**: Each of the four fungal species forms a monophyletic clade with 100% bootstrap support when rooted on *Puccinia triticina*.
- **ProtParam PCA (`results/protparam_pca_scores.csv`)**: PC1 (50.6% variance) and PC2 (26.1% variance) capture 76.7% of total variance across the four intrinsic physicochemical descriptors and separate all four species cleanly without partial-length bias.

### Target-Site Screening

![Target-site screening at CYTB positions 129, 137, and 143](results/target_site_screening.png)
*Figure 1: Target-site residue screening across 22 fungal CYTB proteins, highlighting the G143A variant in Magnaporthe oryzae isolate T22.2 (`YDX54177.1`).*

### Sequence Conservation (Shannon Entropy)

![Per-column Shannon entropy conservation profile of CYTB](results/shannon_entropy_profile.png)
*Figure 2: Per-column Shannon entropy across the 394-column CYTB alignment and zoomed Qo pocket motif (`GYVLPYGQMSLW` and `G143A`).*

### Phylogenetic Reconstruction

![Rooted BLOSUM62 Neighbor-Joining phylogeny of fungal CYTB](results/cytb_phylogeny.png)
*Figure 3: Rooted BLOSUM62 Neighbor-Joining tree (500 bootstrap replicates) using Puccinia triticina as the Basidiomycete outgroup.*

### ProtParam Physicochemical PCA

![PCA biplot and variance explained for ProtParam descriptors](results/protparam_pca.png)
*Figure 4: Principal component biplot and scree plot of standardized ProtParam descriptors (`pI`, `GRAVY`, `aromaticity`, `instability_index`) across all 22 sequences.*

## Project Structure

```text
fungicide-resistance-cytb-profiler/
|-- CITATION.cff
|-- LICENSE
|-- Makefile
|-- pytest.ini
|-- README.md
|-- requirements.txt
|-- run_pipeline.py
|-- data/
|   |-- fetch_log.txt
|   |-- protein_metadata.csv
|   `-- raw_cytb_proteins.fasta
|-- results/
|   |-- aligned_cytb.fasta
|   |-- alignment_summary.txt
|   |-- cytb_phylogeny.nwk
|   |-- cytb_phylogeny.png
|   |-- protparam_pca.png
|   |-- protparam_pca_loadings.csv
|   |-- protparam_pca_scores.csv
|   |-- protparam_pca_variance.csv
|   |-- reference_position_map.csv
|   |-- shannon_entropy_profile.png
|   |-- site_entropy.csv
|   |-- target_site_screening.csv
|   `-- target_site_screening.png
|-- scripts/
|   |-- 01_fetch_cytb.py
|   |-- 02_align_and_screen.py
|   `-- 03_ml_and_plots.py
`-- tests/
    |-- conftest.py
    |-- test_align_and_screen.py
    |-- test_fetch_cytb.py
    `-- test_ml_and_plots.py
```

## Setup and Usage

1. Create or activate `.venv` and install pinned dependencies:

   ```bash
   python -m venv .venv
   .venv/Scripts/python.exe -m pip install -r requirements.txt
   ```

2. Run the full end-to-end pipeline (or skip the NCBI fetch step if `data/` already exists):

   ```bash
   .venv/Scripts/python.exe run_pipeline.py
   .venv/Scripts/python.exe run_pipeline.py --skip-fetch
   ```

3. Run individual stages if needed:

   ```bash
   .venv/Scripts/python.exe scripts/01_fetch_cytb.py
   .venv/Scripts/python.exe scripts/02_align_and_screen.py
   .venv/Scripts/python.exe scripts/03_ml_and_plots.py
   ```

## Testing

Run the offline test suite (unit tests and output verification) or the full suite including live NCBI Entrez verification:

```bash
.venv/Scripts/pytest.exe -v -m "not ncbi"
.venv/Scripts/pytest.exe -v
```

Equivalent `Makefile` targets are `make test-offline` and `make test`.

## License and Citation

Licensed under the MIT License (see `LICENSE`). Citation metadata is provided in `CITATION.cff`.
