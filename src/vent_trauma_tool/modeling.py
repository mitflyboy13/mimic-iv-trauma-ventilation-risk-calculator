"""Training and prediction utilities."""

from __future__ import annotations

import csv
import pickle
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .deployment import load_artifacts
from .inference import checked_probabilities, predict, probe, runtime
from .schema import (
    ALLOWED_FEATURES,
    CATEGORICAL_FEATURES,
    METADATA,
    PROBABILITY,
    TARGET_COLUMN,
    check_versions,
    feature_frame,
    manifest,
)


@dataclass(frozen=True)
class TrainResult:
    model_path: Path
    metrics: dict[str, Any]
    feature_columns: list[str]


def load_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    with path.open(newline="", encoding="utf-8-sig") as stream:
        header = next(csv.reader(stream), [])
    if not header or len(header) != len(set(header)):
        raise ValueError("Expected unique CSV headers.")
    # Keep literal categories such as NA. Numeric fields use the same parser as JSON.
    return pd.read_csv(
        path, keep_default_na=False, na_values=[""], dtype={c: object for c in ALLOWED_FEATURES}
    )


def infer_feature_columns(df, target=TARGET_COLUMN):
    if target != TARGET_COLUMN:
        raise ValueError("Unsupported target.")
    return [n for n in ALLOWED_FEATURES if n in df]


def validate_export(df):
    if not df.columns.is_unique or set(ALLOWED_FEATURES) - set(df):
        raise ValueError("Expected all 33 unique landmark predictors.")
    check_versions(df, required=True)
    if "subject_id" not in df or df.subject_id.isna().any() or df.subject_id.nunique() < 2:
        raise ValueError("Expected multiple nonmissing subject IDs.")
    if "stay_id" not in df or df.stay_id.isna().any() or df.stay_id.duplicated().any():
        raise ValueError("Expected exactly one row per eligible ICU stay.")
    if TARGET_COLUMN not in df or not df[TARGET_COLUMN].isin([0, 1]).all():
        raise ValueError("Export only adjudicated binary outcomes.")


def split_data(
    df: pd.DataFrame,
    target: str,
    test_size: float,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if "subject_id" not in df or df["subject_id"].isna().any() or df["subject_id"].nunique() < 2:
        raise ValueError("Patient-grouped validation requires non-null subject_id and >=2 patients.")
    if "split_group" in df and "is_holdout" not in df:
        raise ValueError("Missing is_holdout. Refusing to replace the supplied split.")
    if "is_holdout" in df:
        labels = df.is_holdout.astype(str).str.strip().str.lower()
        mask = labels.map({"true": True, "false": False, "0": False, "1": True})
        if mask.isna().any():
            raise ValueError("Invalid holdout membership.")
        if (
            "split_group" in df
            and not df.split_group.eq(mask.map({True: "holdout", False: "training"})).fillna(False).all()
        ):
            raise ValueError("Conflicting partition labels.")
        tr, te = df.loc[~mask].copy(), df.loc[mask].copy()
        if (
            not set(tr.subject_id).isdisjoint(te.subject_id)
            or tr[target].nunique() != 2
            or te[target].nunique() != 2
        ):
            raise ValueError("Invalid patient split or single-class partition.")
        return tr, te
    # No encounter-level fallback. Fixed seed, first split with both outcome classes.
    splitter = GroupShuffleSplit(n_splits=100, test_size=test_size, random_state=random_state)
    for train_idx, test_idx in splitter.split(df, groups=df["subject_id"]):
        train_df, test_df = df.iloc[train_idx].copy(), df.iloc[test_idx].copy()
        if train_df[target].nunique() == 2 and test_df[target].nunique() == 2:
            assert set(train_df.subject_id).isdisjoint(test_df.subject_id)
            return train_df, test_df
    raise ValueError("Unable to construct a patient-disjoint split with both outcome classes.")


def build_pipeline(df: pd.DataFrame, feature_columns: list[str]) -> Pipeline:
    categorical_columns = [col for col in feature_columns if col in CATEGORICAL_FEATURES]
    numeric_columns = [col for col in feature_columns if col not in categorical_columns]

    numeric_pipeline = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocess = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
    )

    classifier = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        solver="lbfgs",
    )
    return Pipeline(steps=[("preprocess", preprocess), ("model", classifier)])


def _safe_metrics(y_true: pd.Series, y_prob: np.ndarray) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "n": int(len(y_true)),
        "event_rate": float(np.mean(y_true)),
    }
    if y_true.nunique() == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        metrics["average_precision"] = float(average_precision_score(y_true, y_prob))
        metrics["brier_score"] = float(brier_score_loss(y_true, y_prob))
        y_pred = (y_prob >= 0.5).astype(int)
        metrics["f1_score"] = float(f1_score(y_true, y_pred, zero_division=0))
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        fpr, tpr, roc_thresholds = roc_curve(y_true, y_prob)
        precision, recall, pr_thresholds = precision_recall_curve(y_true, y_prob)
        metrics.update(
            {
                "threshold": 0.5,
                "true_negative": int(tn),
                "false_positive": int(fp),
                "false_negative": int(fn),
                "true_positive": int(tp),
                "sensitivity": float(tp / (tp + fn)) if (tp + fn) else None,
                "specificity": float(tn / (tn + fp)) if (tn + fp) else None,
                "roc_curve": {
                    "false_positive_rate": _round_series(fpr),
                    "true_positive_rate": _round_series(tpr),
                    "thresholds": _round_series(roc_thresholds),
                },
                "precision_recall_curve": {
                    "precision": _round_series(precision),
                    "recall": _round_series(recall),
                    "thresholds": _round_series(pr_thresholds),
                },
            }
        )
    else:
        metrics["warning"] = "Only one outcome class present; discrimination metrics omitted."
    return metrics


def _calibration(y, p):
    # Diagnostics on the untouched holdout. Never fit a calibrator on these observations.
    bins = np.minimum((p * 10).astype(int), 9)
    rows = []
    for i in range(10):
        select = bins == i
        rows.append(
            dict(
                lower=i / 10,
                upper=(i + 1) / 10,
                stays=int(select.sum()),
                mean_prediction=float(p[select].mean()) if select.any() else None,
                observed_success=float(y[select].mean()) if select.any() else None,
            )
        )
    return rows


def train_model(
    input_path: str | Path,
    model_out: str | Path,
    metrics_out: str | Path | None = None,
    target: str = TARGET_COLUMN,
    test_size: float = 0.25,
    random_state: int = 2026,
) -> TrainResult:
    df = load_table(input_path)
    validate_export(df)
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)
    if target != TARGET_COLUMN:
        raise ValueError("Only the audited 48-hour target is supported.")

    if len(df) < 10:
        raise ValueError("At least 10 analyzable rows are required for a train/test split.")

    feature_columns = infer_feature_columns(df, target=target)

    train_df, test_df = split_data(df, target=target, test_size=test_size, random_state=random_state)
    train_x = feature_frame(train_df, feature_columns, training=True)
    test_x = feature_frame(test_df, feature_columns, training=True)
    # Drop wholly missing variables using training data only, not the holdout.
    dropped = [name for name in feature_columns if train_x[name].isna().all()]
    feature_columns = [name for name in feature_columns if name not in dropped]
    if not feature_columns:
        raise ValueError("All audited predictors are missing in training.")
    pipeline = build_pipeline(train_x, feature_columns)
    pipeline.fit(train_x[feature_columns], train_df[target])

    train_prob = checked_probabilities(pipeline, train_x[feature_columns])
    test_prob = checked_probabilities(pipeline, test_x[feature_columns])
    spec = dict(manifest(feature_columns), runtime=runtime())
    supplied = "is_holdout" in df
    metrics = {
        **spec,
        "ignored_extra_columns": sorted(set(df) - set(ALLOWED_FEATURES) - METADATA),
        "split_source": "export" if supplied else "GroupShuffleSplit",
        "random_state": random_state,
        "test_size": None if supplied else test_size,
        "n_train_patients": int(train_df.subject_id.nunique()),
        "n_test_patients": int(test_df.subject_id.nunique()),
        "patient_overlap": 0,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_total": int(len(df)),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "train": _safe_metrics(train_df[target], train_prob),
        "test": _safe_metrics(test_df[target], test_prob),
    }

    metrics["test"]["log_loss"] = float(log_loss(test_df[target], test_prob))
    metrics["holdout_calibration"] = _calibration(test_df[target].to_numpy(), test_prob)
    bundle = {**spec, "pipeline": pipeline, "metrics": metrics}
    raw = pickle.dumps(bundle)
    restored = pickle.loads(raw)  # Only bytes serialized by this process above.
    probe(restored)
    reloaded = checked_probabilities(restored["pipeline"], test_x[feature_columns])
    if not np.allclose(reloaded, test_prob, rtol=0, atol=1e-12) or not np.isclose(
        np.mean((test_df[target].to_numpy() - reloaded) ** 2), metrics["test"]["brier_score"]
    ):
        raise ValueError("Reloaded holdout probabilities or Brier score disagree.")

    model_path = Path(model_out)
    metrics_path = Path(metrics_out) if metrics_out else model_path.with_name("metrics.json")
    if metrics_path != model_path.with_name("metrics.json"):
        raise ValueError("Write metrics.json alongside the pickle for one verified release.")
    calibration = metrics_path.with_name("holdout_calibration.csv")
    paths = [model_path, metrics_path, calibration, Path(input_path)]
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("Input and release files must be distinct.")
    text = _json_dumps(metrics)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_bytes(raw)
    metrics_path.write_text(text, encoding="utf-8")
    pd.DataFrame(metrics["holdout_calibration"]).to_csv(calibration, index=False)
    return TrainResult(model_path=model_path, metrics=metrics, feature_columns=feature_columns)


def load_model(path):
    path = Path(path)
    return load_artifacts(path.parent, model_name=path.name)[0]


def predict_table(model_path, input_path):
    bundle = load_model(model_path)
    df = load_table(input_path)
    # Full corrected exports can contain fields explicitly excluded as all-null in training.
    if TARGET_COLUMN in df or "is_holdout" in df or "prediction_time" in df:
        check_versions(df, required=True)
        df = df.drop(columns=bundle["dropped_all_missing_train"], errors="ignore")
    scores = predict(bundle, df)
    ids = [c for c in ("subject_id", "hadm_id", "stay_id") if c in df]
    out = df[ids].copy()
    out[PROBABILITY] = scores
    out["predicted_liberation_success_48h"] = (scores >= 0.5).astype(int)
    return out


def _json_dumps(payload: dict[str, Any]) -> str:
    import json

    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)


def _round_series(values: np.ndarray) -> list[float | str]:
    output: list[float | str] = []
    for value in values:
        if np.isposinf(value):
            output.append("Infinity")
        elif np.isneginf(value):
            output.append("-Infinity")
        elif np.isnan(value):
            output.append("NaN")
        else:
            output.append(round(float(value), 6))
    return output
