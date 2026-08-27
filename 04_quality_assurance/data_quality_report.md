# Data quality checks

The analytical panel contains 653,999 product-day observations across 484 anonymised products and 3,360 daily inventory snapshots.

The source audit found no arithmetic balance failures under the documented tolerance. Continuity checks identified 5 departures in merchandise and 200 in raw materials. These departures were retained as observed information-record discontinuities rather than silently corrected.

Rows marked as deleted in the source files are excluded during ingestion. Missing product rows are not converted to zero inventory. Product identifiers are anonymised before analytical outputs are produced.

Raw commercial source records are not included in the public repository.
