#!/usr/bin/env python3
"""Temporal machine-learning benchmark for replenishment-event prediction.

This script consumes the anonymised longitudinal panel and runs the temporal
train/validation/holdout replenishment-event benchmark. It writes analytical
metrics and permutation-importance data only. It does not create publication
figures, formatted manuscript tables, or Word assets.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

SEED = 20260826
BASE_FEATURES = [
    "lag_end_stock_1",
    "lag_end_stock_7",
    "lag_receipts_1",
    "issues_ma_7",
    "issues_ma_28",
    "issues_sd_28",
    "intermittency_28",
    "rolling_negative_days_28",
    "rolling_receipt_count_28",
    "days_since_last_receipt",
    "days_since_last_issue",
    "weekday",
    "month",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--panel",
        type=Path,
        required=True,
        help="Path to daily_inventory_panel_anonymised.csv from the base reproducibility package.",
    )
    p.add_argument("--out", type=Path, default=Path("outputs_ai_extension"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    usecols = BASE_FEATURES + [
        "inventory_class",
        "replenishment_event",
        "snapshot_date",
        "product_key",
    ]
    df = pd.read_csv(args.panel, usecols=usecols, parse_dates=["snapshot_date"])
    df["raw_material"] = (df["inventory_class"] == "MATERII").astype(int)
    features = BASE_FEATURES + ["raw_material"]
    df[features] = df[features].replace([np.inf, -np.inf], np.nan)

    train = df[df.snapshot_date < "2025-07-01"].copy()
    valid = df[(df.snapshot_date >= "2025-07-01") & (df.snapshot_date < "2026-01-01")].copy()
    test = df[df.snapshot_date >= "2026-01-01"].copy()

    Xtr, ytr = train[features], train.replenishment_event
    Xv, yv = valid[features], valid.replenishment_event
    Xt, yt = test[features], test.replenishment_event

    models = {
        "Logistic regression": make_pipeline(
            SimpleImputer(strategy="median"),
            RobustScaler(),
            LogisticRegression(
                max_iter=700,
                class_weight="balanced",
                C=1.0,
                solver="lbfgs",
            ),
        ),
        "Random forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=80,
                max_depth=12,
                min_samples_leaf=20,
                class_weight="balanced_subsample",
                n_jobs=4,
                random_state=SEED,
            ),
        ),
    }

    results = []
    for name, model in models.items():
        print(f"Fitting {name}", flush=True)
        model.fit(Xtr, ytr)
        pv = model.predict_proba(Xv)[:, 1]
        pt = model.predict_proba(Xt)[:, 1]

        precision_v, recall_v, thresholds_v = precision_recall_curve(yv, pv)
        f1_v = 2 * precision_v * recall_v / (precision_v + recall_v + 1e-12)
        idx = int(np.nanargmax(f1_v[:-1]))
        threshold = float(thresholds_v[idx])
        pred = (pt >= threshold).astype(int)

        results.append(
            {
                "model": name,
                "training_rows": len(train),
                "validation_rows": len(valid),
                "holdout_rows": len(test),
                "holdout_event_prevalence": float(yt.mean()),
                "validation_roc_auc": float(roc_auc_score(yv, pv)),
                "validation_average_precision": float(average_precision_score(yv, pv)),
                "holdout_roc_auc": float(roc_auc_score(yt, pt)),
                "holdout_average_precision": float(average_precision_score(yt, pt)),
                "holdout_brier": float(brier_score_loss(yt, pt)),
                "threshold_from_validation": threshold,
                "holdout_precision": float(precision_score(yt, pred, zero_division=0)),
                "holdout_recall": float(recall_score(yt, pred, zero_division=0)),
                "holdout_f1": float(f1_score(yt, pred, zero_division=0)),
            }
        )

    res = pd.DataFrame(results)
    res.to_csv(args.out / "ml_holdout_performance.csv", index=False)
    print(res.to_string(index=False), flush=True)

    rf = models["Random forest"]
    sample = test.sample(n=min(10000, len(test)), random_state=SEED)
    perm = permutation_importance(
        rf,
        sample[features],
        sample.replenishment_event,
        n_repeats=3,
        random_state=SEED,
        scoring="average_precision",
        n_jobs=1,
    )
    imp = (
        pd.DataFrame(
            {
                "feature": features,
                "importance_mean": perm.importances_mean,
                "importance_sd": perm.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
    imp.to_csv(args.out / "ml_permutation_importance.csv", index=False)
    print(imp.to_string(index=False), flush=True)

    manifest = {
        "seed": SEED,
        "split": {
            "training": "2021-12-01 to 2025-06-30",
            "validation": "2025-07-01 to 2025-12-31",
            "holdout": "2026-01-01 to 2026-07-07",
        },
        "features": features,
        "models": list(models),
        "holdout_event_prevalence": float(yt.mean()),
        "best_by_average_precision": str(
            res.sort_values("holdout_average_precision", ascending=False).iloc[0]["model"]
        ),
        "best_holdout_average_precision": float(res["holdout_average_precision"].max()),
        "best_holdout_roc_auc": float(
            res.loc[res["holdout_average_precision"].idxmax(), "holdout_roc_auc"]
        ),
        "top_permutation_features": imp.head(8).to_dict("records"),
    }
    (args.out / "ml_analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
