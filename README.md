# Inventory replenishment analysis reproducibility repository

This repository contains the data-processing and analytical code used for the inventory replenishment study. It intentionally excludes manuscript production code, Word-processing utilities, publication-layout scripts, formatted manuscript tables, and figure-generation code.

## Repository contents

- `01_scripts/build_anonymised_panel.py`: constructs the anonymised longitudinal panel from restricted source snapshots.
- `01_scripts/run_inventory_analysis.py`: state, episode, transition, explanatory-model, archetype, sensitivity, and policy-replay analyses.
- `01_scripts/run_replenishment_ml.py`: temporal logistic-regression and random-forest benchmark with permutation importance.
- `02_data/`: data dictionary, panel checksum, and data-access notes.
- `03_analysis_outputs/`: machine-readable analytical results from the documented reference run.
- `04_quality_assurance/`: source-file audit and arithmetic/exclusion checks.
- `05_reproducibility/`: environment files and reproducibility notes.

## Analytical panel

Expected file name:

`daily_inventory_panel_anonymised.csv`

The CSV is distributed separately because the uncompressed file is about 149 MB. Verify its SHA-256 value against `02_data/INPUT_DATA_SHA256.txt` before use.

## Environment

```bash
python -m pip install -r 05_reproducibility/requirements.txt
```

## Statistical analysis

```bash
python 01_scripts/run_inventory_analysis.py \
  --panel daily_inventory_panel_anonymised.csv \
  --out analysis_outputs
```

## Machine-learning analysis

```bash
python 01_scripts/run_replenishment_ml.py \
  --panel daily_inventory_panel_anonymised.csv \
  --out ml_outputs
```

The temporal split is fixed as follows:

- training: 1 December 2021 to 30 June 2025
- validation: 1 July 2025 to 31 December 2025
- holdout: 1 January 2026 to 7 July 2026

The random-forest seed is `20260826`.

## Data boundary

Restricted commercial source records are not included. The public reproducibility path begins with the anonymised analytical panel. The source-to-panel transformation is documented in `build_anonymised_panel.py` for audit purposes.
