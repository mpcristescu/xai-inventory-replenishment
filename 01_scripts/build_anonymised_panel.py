#!/usr/bin/env python3
"""Build the anonymised longitudinal inventory panel from restricted source snapshots.

The source files are not distributed with the repository. This script documents the
processing path from the restricted snapshot archive to the anonymised analytical
panel used by the statistical and machine-learning analyses.
"""
from __future__ import annotations

import argparse
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from dbfread import DBF

EPS = 1e-6


def read_dbf(path: Path) -> pd.DataFrame:
    records = list(DBF(str(path), encoding="cp1250", char_decode_errors="replace", load=True,
                       ignore_missing_memofile=True))
    if not records:
        return pd.DataFrame()
    frame = pd.DataFrame(records)
    frame.columns = [str(c).upper().strip() for c in frame.columns]
    for col in frame.select_dtypes(include=["object", "string"]).columns:
        frame[col] = frame[col].map(lambda x: x.strip() if isinstance(x, str) else x)
    return frame


def numeric(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    for col in columns:
        if col not in frame:
            frame[col] = np.nan
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame


def inventory_files(raw_root: Path) -> list[tuple[Path, str, pd.Timestamp]]:
    pattern = re.compile(r"^s([12])_(\d{2})_(\d{2})_(\d{4})\.dbf$", re.I)
    files: list[tuple[Path, str, pd.Timestamp]] = []
    for folder, cls in [(raw_root / "MARFURI", "MARFURI"), (raw_root / "MATERII", "MATERII")]:
        for path in folder.rglob("*.dbf"):
            match = pattern.match(path.name)
            if not match:
                continue
            date = pd.Timestamp(datetime.strptime("-".join(match.groups()[1:][::-1]), "%Y-%m-%d"))
            files.append((path, cls, date))
    selected: dict[tuple[str, pd.Timestamp], tuple[Path, str, pd.Timestamp]] = {}
    for item in files:
        key = (item[1], item[2])
        if key not in selected or len(item[0].relative_to(raw_root).parts) < len(selected[key][0].relative_to(raw_root).parts):
            selected[key] = item
    return sorted(selected.values(), key=lambda x: (x[1], x[2], x[0].name.lower()))


def build_panel(raw_root: Path, out_panel: Path, qa_dir: Path) -> None:
    qa_dir.mkdir(parents=True, exist_ok=True)
    out_panel.parent.mkdir(parents=True, exist_ok=True)
    files = inventory_files(raw_root)
    by_class = {c: [x for x in files if x[1] == c] for c in ["MARFURI", "MATERII"]}
    expected = pd.date_range("2021-12-01", "2026-07-07", freq="D")
    for cls, paths in by_class.items():
        dates = pd.DatetimeIndex([x[2] for x in paths])
        if len(paths) != 1680 or dates.duplicated().any() or not dates.equals(expected):
            raise RuntimeError(f"Snapshot coverage check failed for {cls}: {len(paths)} files")

    chunks, audit_rows, bad_balance = [], [], []
    for index, (path, cls, date) in enumerate(files, 1):
        data = read_dbf(path)
        data = numeric(data, ["CODP", "STOCI", "CANTI", "CANTE", "PROTOCOL", "STOCF", "PACHIZ"])
        for col in ["STOCI", "CANTI", "CANTE", "PROTOCOL", "STOCF", "PACHIZ"]:
            data[col] = data[col].fillna(0.0)
        data["snapshot_date"] = date
        data["inventory_class"] = cls
        data["gestiune"] = 1 if cls == "MARFURI" else 2
        data["product_key"] = data["inventory_class"] + "_" + data["CODP"].fillna(-1).astype(int).astype(str).str.zfill(6)
        balance_error = (data["STOCI"] + data["CANTI"] - data["CANTE"] - data["PROTOCOL"] - data["STOCF"]).abs()
        failures = int((balance_error > 0.011).sum())
        if failures:
            bad = data.loc[balance_error > 0.011, ["snapshot_date", "inventory_class", "CODP", "STOCI", "CANTI", "CANTE", "PROTOCOL", "STOCF"]].copy()
            bad["balance_error"] = balance_error[balance_error > 0.011]
            bad_balance.append(bad)
        audit_rows.append({"file": str(path.relative_to(raw_root)), "class": cls,
                           "snapshot_date": date.date().isoformat(), "active_rows": len(data),
                           "balance_failures": failures})
        chunks.append(data[["snapshot_date", "inventory_class", "gestiune", "product_key", "CODP",
                            "STOCI", "CANTI", "CANTE", "PROTOCOL", "STOCF", "PACHIZ"]])
        if index % 250 == 0:
            print(f"Processed {index}/{len(files)} snapshots", flush=True)

    panel = pd.concat(chunks, ignore_index=True).sort_values(["product_key", "snapshot_date"]).reset_index(drop=True)
    panel.rename(columns={"STOCI": "begin_stock", "CANTI": "receipts", "CANTE": "recorded_issues",
                          "PROTOCOL": "protocol", "STOCF": "end_stock", "PACHIZ": "purchase_price"}, inplace=True)
    panel["negative_recorded_state"] = (panel.end_stock < -EPS).astype(int)
    panel["zero_recorded_state"] = (panel.end_stock.abs() <= EPS).astype(int)
    panel["positive_recorded_state"] = (panel.end_stock > EPS).astype(int)
    panel["replenishment_event"] = (panel.receipts > EPS).astype(int)
    panel["issue_event"] = (panel.recorded_issues > EPS).astype(int)
    panel["state"] = np.select([panel.negative_recorded_state.eq(1), panel.zero_recorded_state.eq(1)],
                                ["Negative", "Zero"], default="Positive")
    panel["year"] = panel.snapshot_date.dt.year
    panel["month"] = panel.snapshot_date.dt.month
    panel["weekday"] = panel.snapshot_date.dt.dayofweek
    groups = panel.groupby("product_key", group_keys=False)
    panel["lag_end_stock_1"] = groups.end_stock.shift(1)
    panel["lag_end_stock_7"] = groups.end_stock.shift(7)
    panel["lag_receipts_1"] = groups.receipts.shift(1)
    panel["issues_ma_7"] = groups.recorded_issues.transform(lambda s: s.shift(1).rolling(7, min_periods=3).mean())
    panel["issues_ma_14"] = groups.recorded_issues.transform(lambda s: s.shift(1).rolling(14, min_periods=5).mean())
    panel["issues_ma_28"] = groups.recorded_issues.transform(lambda s: s.shift(1).rolling(28, min_periods=10).mean())
    panel["issues_sd_28"] = groups.recorded_issues.transform(lambda s: s.shift(1).rolling(28, min_periods=10).std())
    panel["issues_cv_28"] = panel.issues_sd_28 / panel.issues_ma_28.replace(0, np.nan)
    panel["intermittency_28"] = groups.issue_event.transform(lambda s: 1 - s.shift(1).rolling(28, min_periods=10).mean())
    panel["rolling_negative_days_28"] = groups.negative_recorded_state.transform(lambda s: s.shift(1).rolling(28, min_periods=10).sum())
    panel["rolling_receipt_count_28"] = groups.replenishment_event.transform(lambda s: s.shift(1).rolling(28, min_periods=10).sum())
    panel["days_since_last_receipt"] = groups.replenishment_event.transform(lambda s: s.shift(1).groupby(s.shift(1).cumsum()).cumcount())
    panel["days_since_last_issue"] = groups.issue_event.transform(lambda s: s.shift(1).groupby(s.shift(1).cumsum()).cumcount())
    panel["days_of_supply_proxy"] = panel.end_stock.clip(lower=0) / panel.issues_ma_28.replace(0, np.nan)
    panel["receipt_lot_to_demand_ratio"] = panel.receipts / panel.issues_ma_28.replace(0, np.nan)
    panel["stock_value_proxy"] = panel.end_stock.clip(lower=0) * panel.purchase_price.clip(lower=0)
    panel["next_negative_state"] = groups.negative_recorded_state.shift(-1)

    audit = pd.DataFrame(audit_rows)
    audit.to_csv(qa_dir / "inventory_file_audit.csv", index=False, encoding="utf-8")
    if bad_balance:
        pd.concat(bad_balance, ignore_index=True).to_csv(qa_dir / "arithmetic_balance_failures.csv", index=False, encoding="utf-8")
    else:
        pd.DataFrame(columns=["snapshot_date", "inventory_class", "CODP", "balance_error"]).to_csv(
            qa_dir / "arithmetic_balance_failures.csv", index=False, encoding="utf-8")
    panel.to_csv(out_panel, index=False, encoding="utf-8")
    print(f"Saved {len(panel):,} rows to {out_panel}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--raw-root", type=Path, required=True, help="Restricted source-data directory")
    p.add_argument("--out-panel", type=Path, default=Path("daily_inventory_panel_anonymised.csv"))
    p.add_argument("--qa-dir", type=Path, default=Path("quality_assurance"))
    args = p.parse_args()
    build_panel(args.raw_root.resolve(), args.out_panel.resolve(), args.qa_dir.resolve())


if __name__ == "__main__":
    main()
