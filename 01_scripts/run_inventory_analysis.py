#!/usr/bin/env python3
"""Run the statistical inventory analysis from the anonymised longitudinal panel.

Outputs are analytical data products only. The script does not create manuscript
figures, formatted tables, Word files, or publication-layout assets.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
import statsmodels.api as sm
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.genmod.families import Binomial
from statsmodels.genmod.cov_struct import Exchangeable
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, calinski_harabasz_score, roc_auc_score, silhouette_score
from sklearn.preprocessing import RobustScaler

EPS = 1e-6
RNG = np.random.default_rng(20260801)

def bootstrap_state_ci(panel: pd.DataFrame) -> pd.DataFrame:
    product_stats = panel.groupby(["inventory_class", "product_key"])[["negative_recorded_state", "zero_recorded_state", "positive_recorded_state"]].mean().reset_index()
    rows = []
    for cls, sub in product_stats.groupby("inventory_class"):
        values = sub[["negative_recorded_state", "zero_recorded_state", "positive_recorded_state"]].to_numpy()
        boot = np.array([values[RNG.integers(0, len(values), len(values))].mean(axis=0) for _ in range(500)])
        mean = values.mean(axis=0)
        for label, value, low, high in zip(["Negative", "Zero", "Positive"], mean, np.quantile(boot, .025, axis=0), np.quantile(boot, .975, axis=0)):
            rows.append({"inventory_class": cls, "state": label, "share": value, "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def episodes(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (key, cls), sub in panel.groupby(["product_key", "inventory_class"], sort=False):
        sub = sub.sort_values("snapshot_date").reset_index(drop=True)
        run = None
        for i, row in sub.iterrows():
            if row.negative_recorded_state and run is None:
                run = i
            if run is not None and (not row.negative_recorded_state or i == len(sub) - 1):
                end = i - 1 if not row.negative_recorded_state else i
                ep = sub.iloc[run:end + 1]
                recovery = i - run if not row.negative_recorded_state else np.nan
                receipt_indices = np.where(ep.replenishment_event.to_numpy() == 1)[0]
                rows.append({"product_key": key, "inventory_class": cls, "start_date": ep.snapshot_date.iloc[0], "duration_days": len(ep), "minimum_end_stock": ep.end_stock.min(), "cumulative_negative_magnitude": (-ep.end_stock.clip(upper=0)).sum(), "receipt_events": int(ep.replenishment_event.sum()), "receipt_quantity": ep.receipts.sum(), "days_to_first_receipt": int(receipt_indices[0] + 1) if len(receipt_indices) else np.nan, "days_to_recovery": recovery, "censored": int(pd.isna(recovery))})
                run = None
    return pd.DataFrame(rows)


def transitions(panel: pd.DataFrame) -> pd.DataFrame:
    p = panel.copy()
    p["previous_state"] = p.groupby("product_key").state.shift(1)
    counts = pd.crosstab(p.previous_state, p.state).reindex(index=["Positive", "Zero", "Negative"], columns=["Positive", "Zero", "Negative"], fill_value=0)
    probs = counts.div(counts.sum(axis=1), axis=0)
    out = probs.stack().rename("probability").reset_index().rename(columns={"previous_state": "from_state", "state": "to_state"})
    out["count"] = [int(counts.loc[a, b]) for a, b in zip(out.from_state, out.to_state)]
    return out


def models(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    vars_ = ["lag_end_stock_1", "issues_ma_7", "issues_sd_28", "days_since_last_receipt", "rolling_negative_days_28"]
    work = panel.dropna(subset=vars_ + ["replenishment_event", "next_negative_state"]).copy()
    work = work.replace([np.inf, -np.inf], np.nan).dropna(subset=vars_)
    for c in vars_:
        scale = work[c].std()
        if scale and np.isfinite(scale): work[c] = (work[c] - work[c].mean()) / scale
    work["raw_material"] = (work.inventory_class == "MATERII").astype(int)
    work["intercept"] = 1.0
    predictors = ["intercept"] + vars_ + ["raw_material"]
    sample = work.sample(min(len(work), 120000), random_state=20260801)
    try:
        fit_r = GEE(sample.replenishment_event, sample[predictors], groups=sample.product_key, family=Binomial(), cov_struct=Exchangeable()).fit()
    except Exception:
        fit_r = sm.GLM(sample.replenishment_event, sample[predictors], family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": sample.product_key})
    negvars = ["end_stock", "issues_ma_7", "issues_sd_28", "days_since_last_receipt", "replenishment_event"]
    # Model the onset of a negative recorded state among records that are not
    # already negative. This avoids deterministic persistence within episodes.
    nwork = work.loc[work.negative_recorded_state.eq(0)].dropna(subset=negvars).copy()
    for c in ["end_stock", "issues_ma_7", "issues_sd_28", "days_since_last_receipt"]:
        sd = nwork[c].std()
        if sd and np.isfinite(sd): nwork[c] = np.clip((nwork[c] - nwork[c].mean()) / sd, -8, 8)
    nwork["intercept"] = 1.0
    # The second outcome is rare and highly autocorrelated. A product-clustered
    # GLM is numerically more stable here than exchangeable GEE.
    n_sample = nwork.sample(min(len(nwork), 120000), random_state=20260802)
    nx = n_sample[negvars + ["raw_material"]].to_numpy(dtype=float)
    ny = n_sample.next_negative_state.to_numpy(dtype=int)
    nlr = LogisticRegression(C=10.0, solver="lbfgs", max_iter=1000, class_weight="balanced").fit(nx, ny)
    nx1 = np.column_stack([np.ones(len(nx)), nx])
    prob = np.clip(nlr.predict_proba(nx)[:, 1], 1e-8, 1 - 1e-8)
    cov = np.linalg.pinv((nx1.T * (prob * (1 - prob))) @ nx1)
    nparams = np.r_[nlr.intercept_, nlr.coef_.ravel()]
    nse = np.sqrt(np.diag(cov))
    def tab(fit, label):
        ci = fit.conf_int()
        return pd.DataFrame({"model": label, "predictor": fit.params.index, "odds_ratio": np.exp(fit.params.values), "ci_low": np.exp(np.asarray(ci)[:, 0]), "ci_high": np.exp(np.asarray(ci)[:, 1]), "p_value": fit.pvalues.values})
    scores = fit_r.predict(sample[predictors])
    diag = {"receipt_model_n": int(len(sample)), "receipt_auc": float(roc_auc_score(sample.replenishment_event, scores)), "receipt_average_precision": float(average_precision_score(sample.replenishment_event, scores)), "negative_model_n": int(len(n_sample))}
    ntable = pd.DataFrame({"model": "Next-day negative recorded state onset", "predictor": ["intercept"] + negvars + ["raw_material"], "odds_ratio": np.exp(nparams), "ci_low": np.exp(nparams - 1.96 * nse), "ci_high": np.exp(nparams + 1.96 * nse), "p_value": 2 * norm.sf(np.abs(nparams / nse))})
    return tab(fit_r, "Receipt event"), ntable, diag


def archetypes(panel: pd.DataFrame, eps=EPS) -> tuple[pd.DataFrame, dict]:
    items = []
    for (key, cls), sub in panel.groupby(["product_key", "inventory_class"]):
        receipt_days = sub.loc[sub.receipts > eps, "snapshot_date"]
        if len(sub) < 180 or len(receipt_days) < 5: continue
        intervals = receipt_days.diff().dt.days.dropna()
        pre = sub.loc[sub.receipts > eps, "lag_end_stock_1"].dropna()
        neg_eps = (sub.end_stock < -eps)
        ep = episodes(sub)
        items.append({"product_key": key, "inventory_class": cls, "receipt_share": (sub.receipts > eps).mean(), "receipt_interval_median": intervals.median(), "receipt_interval_cv": intervals.std() / intervals.mean() if intervals.mean() else np.nan, "lot_to_issue": sub.loc[sub.receipts > eps, "receipts"].median() / sub.recorded_issues.mean() if sub.recorded_issues.mean() else np.nan, "pre_receipt_stock_proxy": pre.median(), "receipt_after_nonpositive": ((sub.receipts > eps) & (sub.lag_end_stock_1 <= eps)).sum() / (sub.receipts > eps).sum(), "negative_share": neg_eps.mean(), "median_recovery": ep.days_to_recovery.median() if len(ep) else np.nan, "issue_intermittency": 1 - sub.issue_event.mean(), "issue_cv": sub.recorded_issues.std() / sub.recorded_issues.mean() if sub.recorded_issues.mean() else np.nan, "positive_coverage": sub.days_of_supply_proxy.replace([np.inf, -np.inf], np.nan).median()})
    a = pd.DataFrame(items).replace([np.inf, -np.inf], np.nan)
    features = [c for c in a.columns if c not in ["product_key", "inventory_class"]]
    x = SimpleImputer(strategy="median").fit_transform(a[features])
    x = RobustScaler().fit_transform(x)
    candidates = []
    for k in range(2, min(7, len(a)-1)+1):
        model = KMeans(n_clusters=k, n_init=50, random_state=20260801).fit(x)
        candidates.append((k, silhouette_score(x, model.labels_), calinski_harabasz_score(x, model.labels_), model))
    best = max(candidates, key=lambda q: q[1])
    a["archetype"] = best[3].labels_ + 1
    labels = {i: f"Archetype {i}" for i in sorted(a.archetype.unique())}
    a["archetype_label"] = a.archetype.map(labels)
    return a, {"k": int(best[0]), "silhouette": float(best[1]), "calinski_harabasz": float(best[2]), "features": features}


def policy_replay(panel: pd.DataFrame) -> pd.DataFrame:
    train = panel[panel.snapshot_date <= "2025-12-31"]
    holdout = panel[panel.snapshot_date >= "2026-01-01"].copy()
    rows = []
    for key, hs in holdout.groupby("product_key"):
        tr = train[train.product_key == key]
        if len(tr) < 180 or hs.recorded_issues.sum() <= 0: continue
        positives = tr.loc[tr.receipts > EPS, "receipts"]
        pre = tr.loc[tr.receipts > EPS, "lag_end_stock_1"].dropna()
        demand = tr.recorded_issues.tail(56)
        if len(positives) < 3 or pre.empty or demand.mean() <= 0: continue
        s = pre.median(); q = positives.median(); S = tr.loc[tr.receipts > EPS, "end_stock"].quantile(.75)
        start = tr.end_stock.iloc[-1]
        scenarios = {"Historical recorded trajectory": None, "Fixed reorder point": "fixed", "Order-up-to (s,S)": "orderupto", "Periodic review (7,S)": "periodic", "Adaptive coverage (LT=1)": "adaptive"}
        for policy, kind in scenarios.items():
            inv = float(start); values=[]; neg=[]; events=0; lots=[]
            for j, (_, day) in enumerate(hs.sort_values("snapshot_date").iterrows()):
                issue = float(day.recorded_issues)
                if kind is None:
                    inv = float(day.end_stock); order = float(day.receipts)
                else:
                    order = 0.0
                    if kind == "fixed" and inv <= s: order = q
                    elif kind == "orderupto" and inv <= s: order = max(S - inv, 0)
                    elif kind == "periodic" and j % 7 == 0: order = max(S - inv, 0)
                    elif kind == "adaptive":
                        d = max(float(demand.mean()), 0); sd = float(demand.std()) if len(demand) > 1 else 0
                        threshold = d + 1.28 * sd
                        if inv <= threshold: order = max(3 * d - inv, 0)
                    inv += order - issue
                values.append(inv); neg.append(min(inv, 0));
                if order > EPS: events += 1; lots.append(order)
            rows.append({"product_key": key, "inventory_class": hs.inventory_class.iloc[0], "policy": policy, "negative_day_share": float(np.mean(np.array(values) < 0)), "cumulative_negative_magnitude": float(-np.sum(neg)), "mean_positive_inventory": float(np.mean(np.maximum(values, 0))), "receipt_events": events, "mean_lot_size": float(np.mean(lots)) if lots else 0.0})
    return pd.DataFrame(rows)




def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("analysis_outputs"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    panel = pd.read_csv(args.panel, parse_dates=["snapshot_date"], low_memory=False)
    required = {
        "snapshot_date", "inventory_class", "product_key", "begin_stock", "end_stock", "receipts",
        "recorded_issues", "negative_recorded_state", "zero_recorded_state", "positive_recorded_state",
        "replenishment_event", "state", "lag_end_stock_1", "issues_ma_7", "issues_sd_28",
        "days_since_last_receipt", "rolling_negative_days_28", "next_negative_state", "issue_event",
        "days_of_supply_proxy"
    }
    missing = sorted(required.difference(panel.columns))
    if missing:
        raise SystemExit(f"Missing required panel columns: {missing}")

    state_profile = bootstrap_state_ci(panel)
    ep = episodes(panel)
    trans = transitions(panel)
    receipt_model, negative_model, diagnostics = models(panel)
    arche, arche_info = archetypes(panel)
    policy = policy_replay(panel)

    sensitivity = pd.DataFrame([
        {
            "threshold": threshold,
            "MARFURI_share": float((panel.loc[panel.inventory_class.eq("MARFURI"), "end_stock"] < -threshold).mean()),
            "MATERII_share": float((panel.loc[panel.inventory_class.eq("MATERII"), "end_stock"] < -threshold).mean()),
        }
        for threshold in [1e-6, 0.001, 0.01]
    ])

    state_profile.to_csv(args.out / "inventory_state_profile.csv", index=False)
    ep.to_csv(args.out / "negative_state_episodes.csv", index=False)
    trans.to_csv(args.out / "state_transition_probabilities.csv", index=False)
    receipt_model.to_csv(args.out / "receipt_event_model.csv", index=False)
    negative_model.to_csv(args.out / "negative_state_onset_diagnostic.csv", index=False)
    arche.to_csv(args.out / "replenishment_archetypes_product_level.csv", index=False)
    policy.to_csv(args.out / "policy_replay_product_level.csv", index=False)
    sensitivity.to_csv(args.out / "negative_state_threshold_sensitivity.csv", index=False)

    continuity = (
        panel.dropna(subset=["lag_end_stock_1"])
        .assign(continuity_gap=lambda x: x.begin_stock - x.lag_end_stock_1)
        .groupby("inventory_class")
        .agg(
            continuity_compared=("continuity_gap", "size"),
            continuity_breaks=("continuity_gap", lambda x: int((x.abs() > 0.011).sum())),
            median_abs_gap=("continuity_gap", lambda x: float(x.abs().median())),
        )
        .reset_index()
    )
    continuity.to_csv(args.out / "continuity_summary.csv", index=False)

    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "panel_rows": int(len(panel)),
        "products": int(panel.product_key.nunique()),
        "episodes": int(len(ep)),
        "receipt_model": diagnostics,
        "archetypes": arche_info,
        "policy_products": int(policy.product_key.nunique()) if len(policy) else 0,
    }
    (args.out / "inventory_analysis_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    print(json.dumps(manifest, indent=2, default=str))


if __name__ == "__main__":
    main()
