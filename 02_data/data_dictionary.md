# Data dictionary

| Variable | Definition |
|---|---|
| `snapshot_date` | Date parsed from the DBF filename. |
| `inventory_class` | MARFURI or MATERII. |
| `product_key` | Anonymised inventory-class and product-code key. |
| `begin_stock` | Recorded start-of-day inventory. |
| `receipts` | Recorded daily receipts. |
| `recorded_issues` | Recorded daily issues. |
| `protocol` | Recorded protocol issues. |
| `end_stock` | Recorded end-of-day inventory. |
| `negative_recorded_state` | `end_stock < -1e-6`. |
| `replenishment_event` | `receipts > 1e-6`. |
| `lag_end_stock_1` | Previous recorded end inventory. |
| `issues_ma_7` | Trailing seven-day recorded-issue mean, excluding the outcome day. |
| `rolling_negative_days_28` | Trailing 28-day count of negative recorded states, excluding the outcome day. |
