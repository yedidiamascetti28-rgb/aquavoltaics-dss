"""Time-series ML models for anomaly detection and hypoxia/biofilter early warning."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ANOMALY_FEATURE_COLS = [
    "do_mg_l",
    "ph",
    "temp_c",
    "tan_mg_l",
    "nitrate_mg_l",
    "ec_ms_cm",
    "do_delta_1h",
    "ph_delta_3h",
]

EARLY_WARNING_FEATURE_COLS = [
    "temp_c",
    "do_mg_l",
    "do_pct_sat",
    "ph",
    "salinity_ppt",
    "tan_mg_l",
    "nh3_mg_l",
    "nitrate_mg_l",
    "no3_to_tan_ratio",
    "turbidity_ntu",
    "solar_irradiance_w_m2",
    "feeding_activity_idx",
    "feed_6h_sum",
    "hour_sin",
    "hour_cos",
    "do_delta_1h",
    "do_delta_3h",
    "tan_delta_3h",
    "temp_delta_3h",
    "do_roll_mean_6h",
    "do_roll_min_6h",
    "do_roll_std_6h",
    "tan_roll_mean_6h",
    "temp_roll_mean_24h",
]


def train_anomaly_detector(
    raw_df: pd.DataFrame,
    contamination: float = 0.03,
    seed: int = 42,
) -> dict[str, Any]:
    """Train an unsupervised IsolationForest on raw telemetry to detect sensor faults & anomalies."""
    work = raw_df.copy()
    work["do_delta_1h"] = work["do_mg_l"].diff(1).fillna(0.0)
    work["ph_delta_3h"] = work["ph"].diff(3).fillna(0.0)

    X = work[ANOMALY_FEATURE_COLS].fillna(0.0)
    split_idx = max(10, int(len(work) * 0.75))

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "iso_forest",
                IsolationForest(
                    n_estimators=150,
                    contamination=contamination,
                    random_state=seed,
                ),
            ),
        ]
    )
    pipeline.fit(X.iloc[:split_idx])

    preds = pipeline.predict(X) == -1
    scores = -pipeline.decision_function(X)

    metrics: dict[str, float] = {}
    if "is_sensor_fault" in work.columns:
        y_true_test = work["is_sensor_fault"].iloc[split_idx:].astype(int)
        y_pred_test = preds[split_idx:].astype(int)
        metrics = {
            "test_precision": float(precision_score(y_true_test, y_pred_test, zero_division=0)),
            "test_recall": float(recall_score(y_true_test, y_pred_test, zero_division=0)),
            "test_f1": float(f1_score(y_true_test, y_pred_test, zero_division=0)),
            "flagged_pct": float(preds.mean() * 100.0),
        }

    return {
        "model": pipeline,
        "anomaly_flags": preds,
        "anomaly_scores": scores,
        "metrics": metrics,
    }


def train_early_warning_model(
    df_with_targets: pd.DataFrame,
    target_col: str = "target_hypoxia_6h",
    n_splits: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Train a leakage-free time-series early warning classifier using TimeSeriesSplit."""
    data = df_with_targets.dropna(subset=EARLY_WARNING_FEATURE_COLS + [target_col]).reset_index(drop=True)
    X = data[EARLY_WARNING_FEATURE_COLS]
    y = data[target_col].astype(int)

    tscv = TimeSeriesSplit(n_splits=n_splits)
    cv_pr_aucs: list[float] = []
    cv_recalls: list[float] = []

    for train_idx, val_idx in tscv.split(X):
        y_train_fold, y_val_fold = y.iloc[train_idx], y.iloc[val_idx]
        if y_train_fold.nunique() < 2 or y_val_fold.nunique() < 2:
            continue
        clf = HistGradientBoostingClassifier(
            max_depth=4,
            learning_rate=0.06,
            max_iter=150,
            class_weight="balanced",
            random_state=seed,
        )
        clf.fit(X.iloc[train_idx], y_train_fold)
        probs = clf.predict_proba(X.iloc[val_idx])[:, 1]
        cv_pr_aucs.append(float(average_precision_score(y_val_fold, probs)))
        cv_recalls.append(float(recall_score(y_val_fold, (probs >= 0.5).astype(int), zero_division=0)))

    # Final chronological holdout (first 75% train, last 25% test — strictly no shuffling)
    split_idx = int(len(data) * 0.75)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    if y_train.nunique() < 2:
        test_results = data.iloc[split_idx:][["timestamp", "do_mg_l", "tan_mg_l", "temp_c", target_col]].copy()
        test_results["predicted_risk_prob"] = 0.0
        test_results["predicted_alert"] = 0
        empty_imp = pd.DataFrame({"feature": EARLY_WARNING_FEATURE_COLS, "importance": 0.0})
        return {
            "model": None,
            "metrics": {
                "cv_pr_auc_mean": 0.0,
                "cv_recall_mean": 0.0,
                "holdout_pr_auc": 0.0,
                "holdout_roc_auc": 0.0,
                "holdout_precision": 0.0,
                "holdout_recall": 0.0,
                "holdout_f1": 0.0,
                "positive_rate_pct": float(y_test.mean() * 100.0),
            },
            "feature_importances": empty_imp,
            "test_predictions": test_results,
        }

    final_model = HistGradientBoostingClassifier(
        max_depth=4,
        learning_rate=0.06,
        max_iter=150,
        class_weight="balanced",
        random_state=seed,
    )
    final_model.fit(X_train, y_train)

    test_probs = final_model.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= 0.5).astype(int)

    has_both_classes = y_test.nunique() == 2
    metrics = {
        "cv_pr_auc_mean": float(np.mean(cv_pr_aucs)) if cv_pr_aucs else 0.0,
        "cv_recall_mean": float(np.mean(cv_recalls)) if cv_recalls else 0.0,
        "holdout_pr_auc": float(average_precision_score(y_test, test_probs)) if has_both_classes else 0.0,
        "holdout_roc_auc": float(roc_auc_score(y_test, test_probs)) if has_both_classes else 0.0,
        "holdout_precision": float(precision_score(y_test, test_preds, zero_division=0)),
        "holdout_recall": float(recall_score(y_test, test_preds, zero_division=0)),
        "holdout_f1": float(f1_score(y_test, test_preds, zero_division=0)),
        "positive_rate_pct": float(y_test.mean() * 100.0),
    }

    if has_both_classes:
        perm = permutation_importance(
            final_model, X_test, y_test, n_repeats=5, random_state=seed, scoring="average_precision"
        )
        imp_vals = perm.importances_mean
    else:
        imp_vals = np.zeros(len(EARLY_WARNING_FEATURE_COLS))

    importances = (
        pd.DataFrame(
            {
                "feature": EARLY_WARNING_FEATURE_COLS,
                "importance": imp_vals,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    test_results = data.iloc[split_idx:][["timestamp", "do_mg_l", "tan_mg_l", "temp_c", target_col]].copy()
    test_results["predicted_risk_prob"] = test_probs
    test_results["predicted_alert"] = test_preds

    return {
        "model": final_model,
        "metrics": metrics,
        "feature_importances": importances,
        "test_predictions": test_results,
    }
