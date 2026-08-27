# Analytical data

The analyses use `daily_inventory_panel_anonymised.csv`, an anonymised derived panel with 653,999 product-day observations.

The panel is not stored in the Git repository because its uncompressed size exceeds GitHub's normal per-file limit. Distribute it separately as a release asset or another research-data attachment and verify it against `INPUT_DATA_SHA256.txt` before running the scripts.

Restricted source records are not distributed. `01_scripts/build_anonymised_panel.py` documents the transformation from those restricted sources to the anonymised panel.
