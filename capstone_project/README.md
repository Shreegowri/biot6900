# Breast cancer response prediction from a single-cell atlas

I tested whether six cell-type scores improve prediction of pathological complete response (pCR) after preoperative breast cancer treatment. All model comparisons use the same 955 I-SPY2 participants, including 307 with pCR.

## Quick check

Run the commands below from the top of this repository. The first check uses only Python 3.12 and the included tables.

```sh
cd capstone_project
python -m phase7.check
```

This recalculates 19 model summaries and 25 paired comparisons from [380 rows of held-out results](evidence/phase7/clinical/metrics.tsv). For example, the ridge model with receptor RNA, MammaPrint and treatment arm gives AUROC 0.7455 and Brier score 0.18138. Adding the six cell-type scores gives 0.7711 and 0.17457. See the [full comparison](evidence/phase7/clinical/summary.tsv).

## Environment and figures

Stay in `capstone_project` for the remaining commands. I used [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.9.18 and CPython 3.12.14 on Windows 11 x64. The analysis ran on an AMD Ryzen Threadripper 1950X with 16 cores and 128 GiB RAM. All models run on CPU. No GPU, CUDA or R installation is required.

```sh
uv sync --locked
uv run --locked python -m pytest -q
uv run --locked python -m figures.atlas_map
uv run --locked python -m figures.final_figures
```

The figure scripts use the included tables and write three PNGs to `reports/figures/`. If you prefer pip, activate a Python 3.12 virtual environment, run `python -m pip install --require-hashes -r requirements.txt` and omit `uv run --locked` from the commands.

## Refit from the source data

Allow about 30 GB of free space. The first run downloads about 13 GB. The [source manifests](sources/) record file locations and checksums. Each step depends on earlier outputs, so stop if a command fails. Run with `--jobs 1` where available to reduce memory use.

```sh
uv run --locked python -m audit.run --fetch
uv run --locked python -m phase2.run --fetch --jobs 2
uv run --locked python -m phase3.run
uv run --locked python -m phase3b.run --fetch --jobs 4
uv run --locked python -m phase7.run --jobs 4
```

1. `audit` checks file hashes, study-specific patient IDs, assay mappings and cohort sizes.
2. `phase2` checks cell quality and reconstructs the discovery population from the [Chen atlas](https://doi.org/10.1093/nargab/lqaf217).
3. `phase3` matches single-cell and bulk profiles within the [Wu study](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE176078) and fixes the [I-SPY2 cohort](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE194040). The subgroup audit uses clinical records from [I-SPY2](https://doi.org/10.7937/TCIA.D8Z0-9T85) and [ACRIN 6698](https://doi.org/10.7937/TCIA.KK02-6D95).
4. `phase3b` checks the [Bordet spatial specimens](https://zenodo.org/records/14204217) and additional cohort metadata. The [Fu archive](https://zenodo.org/records/15799566) requires HTTP byte ranges. If a proxy blocks those requests, extract `gex_all.h5ad` and `GEX_OBS_Lineage.csv` from `Source Data/Figure1/` into `data/raw/phase3b/` and rerun this step.
5. `phase7` derives identity markers and NMF programs, checks their transfer to bulk and spatial measurements, and fixes the [gene panels](evidence/phase7/selected.tsv) before clinical fitting. It runs the gene-level checks, ridge regression, neural network and feature ablations across 20 repetitions of five-fold evaluation. The modules numbered 4 through 6 supply shared functions. No separate runs are needed for them.

## Verify a completed run

```sh
uv run --locked python -m phase7.run --verify
uv run --locked python -m figures.atlas_map --rebuild
```

The pipeline compares locally generated tables with [reference results](evidence/phase7/) and checks the patient splits. A mismatch stops verification. Check the source hashes, Python environment and numerical libraries before investigating differences. Keep `data/`, `work/` and `reports/` local. They contain study files, intermediate results, predictions and regenerated figures.
