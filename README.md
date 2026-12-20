# tcm-monomer-docking — analysis code, frozen results and source data

Code and data mirror for the methods release **v1.2.0-methods**.

- Zenodo record (this version): https://doi.org/10.5281/zenodo.25457166
- Zenodo concept DOI: https://doi.org/10.5281/zenodo.24939277
- Licence: MIT (see `LICENSE`)

## Contents

| Path | What it is |
|---|---|
| `scripts/` | 31 analysis scripts (holdout evaluation, ceiling tests, decoy-similarity gradient, cross-scorer comparison, pre-registered validation, reporting checklist, self-match audit) |
| `datasets/` | 163 frozen result JSON files from the earlier release |
| `source_data/` | 5 figure source-data CSV files (Figures 1-3, fixed-N scaling, full-library fixed-N grid) |
| `post_deposit_results/` | 53 post-deposit result files (50 JSON + 3 CSV) listed with SHA-256 prefixes in Supplementary Note 15 of the manuscript |
| `docs/` | analysis report, changelog, paper version and reporting checklist |
| `Makefile`, `MANIFEST.sha256` | build and integrity manifest |

## Scope

Analysis pipeline accompanying the manuscript on pool-construction effects in
virtual-screening enrichment. The standalone leakage-audit CLI is archived
separately under the same concept DOI (v1.0.2, doi:10.5281/zenodo.24939278).

## Citation

Please cite the Zenodo record (v1.2.0-methods) when using these files; see `CITATION.cff`.
