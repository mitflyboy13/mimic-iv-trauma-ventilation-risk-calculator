"""Numerical regression against a direct, independent DataFrame prediction."""

import copy
import json
import pickle
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import web_server as web
from vent_trauma_tool import deployment as delivery
from vent_trauma_tool.inference import predict, probability, validate_bundle
from vent_trauma_tool.modeling import load_model, predict_table, train_model
from vent_trauma_tool.schema import (
    ALLOWED_FEATURES,
    CATEGORICAL_FEATURES,
    PROBABILITY,
    TARGET_COLUMN,
    InputError,
    feature_frame,
    manifest,
)

REPRO = {"ph_last_6h": 7.38, "lactate_max_24h": 2.4, "respiratory_rate_total_last_6h": 21}
TOL = 1e-12


def reference(bundle, values):
    # Independent of the shared parser. Missing categoricals must have object dtype.
    frame = pd.DataFrame(
        {
            c: pd.Series([values.get(c, np.nan)], dtype=object if c in CATEGORICAL_FEATURES else float)
            for c in bundle["feature_columns"]
        }
    )
    return bundle["pipeline"].predict_proba(frame)[0, 1]


def test_december_22(release, tmp_path, monkeypatch):
    assert len(ALLOWED_FEATURES) == len(set(ALLOWED_FEATURES)) == 33
    assert release["feature_columns"] == list(ALLOWED_FEATURES)
    assert web.initialize_model()
    monkeypatch.setattr(web, "_MODEL", release)
    expected = reference(release, REPRO)
    with patch.object(
        release["pipeline"], "predict_proba", wraps=release["pipeline"].predict_proba
    ) as capture:
        score, _ = web.calculate_probability(REPRO)
        submitted = capture.call_args.args[0]
    assert list(submitted.columns) == list(ALLOWED_FEATURES)
    assert submitted.iloc[0][list(REPRO)].to_dict() == REPRO
    assert submitted.drop(columns=list(REPRO)).isna().all().all()
    assert score == pytest.approx(expected, abs=TOL)
    assert score != pytest.approx(reference(release, dict.fromkeys(REPRO, 0)), abs=1e-6)
    for key in REPRO:
        changed = dict(REPRO, **{key: 0})
        assert abs(probability(release, changed) - score) > 1e-6
    data = tmp_path / "case.csv"
    output = tmp_path / "results.csv"
    pd.DataFrame([dict(reversed(list(REPRO.items()))), dict(REPRO, ph_last_6h=None)]).to_csv(
        data, index=False
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "vent_trauma_tool.cli",
            "predict",
            "--input",
            str(data),
            "--output",
            str(output),
            "--model",
            str(tmp_path / "trauma_vent_model.pkl"),
        ],
        check=True,
    )
    np.testing.assert_allclose(
        pd.read_csv(output)[PROBABILITY],
        [expected, reference(release, dict(REPRO, ph_last_6h=np.nan))],
        atol=TOL,
        rtol=0,
    )


def test_all_fields_and_missingness(release, rows, tmp_path):
    full = rows.loc[1, list(ALLOWED_FEATURES)].to_dict()
    full.update(REPRO, low_support_proxy=0, rsbi_proxy_last_6h=74.25, gender="unseen")
    expected = reference(release, full)
    encoded = {k: str(v) for k, v in reversed(list(full.items()))}
    assert probability(release, encoded) == pytest.approx(expected, abs=TOL)
    assert web.normalize_features(encoded) == full
    minimal = reference(release, REPRO)
    for missing in ("", "  ", None, np.nan, pd.NA):
        payload = dict(REPRO, age=missing, gender=missing, low_support_proxy=missing)
        assert probability(release, payload) == pytest.approx(minimal, abs=TOL)
    assert probability(release, dict(REPRO, age=0)) != pytest.approx(minimal, abs=1e-6)
    df = pd.DataFrame([full, dict(full, gender=None, low_support_proxy=None)])
    df["subject_id"] = [4, 5]
    df["feature_schema_version"] = "landmark_v2_core"
    df["endpoint_version"] = "transfer_v3"
    df.to_csv(tmp_path / "batch.csv", index=False)
    result = predict_table(tmp_path / "trauma_vent_model.pkl", tmp_path / "batch.csv")
    assert result.subject_id.tolist() == [4, 5]
    np.testing.assert_allclose(result[PROBABILITY], predict(release, df), rtol=0, atol=TOL)


def test_split_metrics_and_reloaded_calibration(rows, release, tmp_path):
    train = rows[~rows.is_holdout]
    test = rows[rows.is_holdout]
    pre = release["pipeline"]["preprocess"].named_transformers_
    numeric = [c for c in ALLOWED_FEATURES if c not in CATEGORICAL_FEATURES]
    np.testing.assert_allclose(pre["numeric"][0].statistics_, train[numeric].median())
    assert (
        list(pre["categorical"][0].statistics_)
        == train[list(CATEGORICAL_FEATURES)].mode().iloc[0].tolist()
    )
    metrics = release["metrics"]
    assert metrics["patient_overlap"] == 0 and metrics["n_test_patients"] == 15
    assert metrics["split_source"] == "export"
    p = predict(release, test)
    y = test[TARGET_COLUMN].to_numpy()
    assert metrics["test"]["brier_score"] == pytest.approx(np.mean((p - y) ** 2), abs=TOL)
    bins = pd.read_csv(tmp_path / "holdout_calibration.csv")
    assert len(bins) == 10 and bins.stays.sum() == len(test)
    for i, row in bins.iterrows():
        mask = np.minimum((p * 10).astype(int), 9) == i
        assert row.stays == mask.sum()
        if mask.any():
            assert row.mean_prediction == pytest.approx(p[mask].mean(), abs=TOL)
            assert row.observed_success == pytest.approx(y[mask].mean(), abs=TOL)


def test_train_only_drop_extras_and_group_split(rows, tmp_path):
    rows.loc[~rows.is_holdout, "gender"] = None
    extras = ["icu_los_days", "hospital_los_days", "death_48h", "iss_proxy", "new_outcome"]
    rows[extras] = 999
    src, dest = tmp_path / "export.csv", tmp_path / "model.pkl"
    rows.to_csv(src, index=False)
    result = train_model(src, dest)
    assert result.metrics["dropped_all_missing_train"] == ["gender"]
    assert result.metrics["ignored_extra_columns"] == sorted(extras)
    assert not set(extras).intersection(result.feature_columns)
    with pytest.raises(InputError):
        probability(load_model(dest), dict(REPRO, gender="M"))
    rows.drop(columns=extras).to_csv(src, index=False)
    assert len(predict_table(dest, src)) == len(rows)
    rows.drop(columns="is_holdout").to_csv(src, index=False)
    result = train_model(src, dest)
    assert (
        result.metrics["n_train_patients"] + result.metrics["n_test_patients"]
        == rows.subject_id.nunique()
    )
    assert result.metrics["patient_overlap"] == 0


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"age": None},
        {"ph_last_6h": "NaN"},
        {"age": "??"},
        {"age": np.inf},
        {"age": False},
        {"age": [1]},
        {"gender": 2},
        {"sbt_mode_proxy": 0.5},
        {"ph_last_6H": 7},
        {"subject_id": 3},
        {"icu_los_days": 1},
        {TARGET_COLUMN: 1},
    ],
)
def test_invalid_input(bad):
    with pytest.raises(InputError):
        feature_frame(bad, list(ALLOWED_FEATURES))


def test_export_errors(rows, tmp_path):
    source = tmp_path / "test.csv"
    out = tmp_path / "model.pkl"
    for bad in (
        rows.drop(columns="ph_last_6h"),
        rows.drop(columns="endpoint_version"),
        rows.assign(feature_schema_version="legacy"),
        rows.assign(endpoint_version="old"),
        rows.assign(subject_id=1),
        rows.assign(stay_id=1),
        rows.assign(is_holdout=False),
        rows.assign(liberation_success_48h=0.2),
        rows.assign(liberation_success_48h=None),
        rows.assign(is_holdout=rows.stay_id % 2 == 0),
    ):
        bad.to_csv(source, index=False)
        with pytest.raises(ValueError):
            train_model(source, out)
    source.write_text("age,age\n12,13\n")
    with pytest.raises(ValueError, match="unique"):
        train_model(source, out)
    assert not out.exists()


def test_bad_release_never_ready(release, tmp_path, monkeypatch):
    monkeypatch.setattr(web, "_MODEL", release)
    model = tmp_path / "trauma_vent_model.pkl"
    for key, bad in (
        ("bundle_version", None),
        ("endpoint_version", "old"),
        ("target", "failure"),
        ("schema_sha256", "x"),
        ("runtime", {}),
        ("positive_class", 0),
        ("feature_schema_version", "old"),
        ("feature_columns", ["ph_last_6h"] * 2),
        ("feature_columns", release["feature_columns"][::-1]),
        ("feature_columns", ["icu_los_days"]),
    ):
        model.write_bytes(pickle.dumps(dict(release, **{key: bad})))
        assert not web.initialize_model() and web.load_model_bundle() is None
        with pytest.raises(delivery.ArtifactError):
            load_model(model)
    model.write_bytes(pickle.dumps(release))
    (tmp_path / "metrics.json").write_text(json.dumps(dict(release["metrics"], n_total=1)))
    with pytest.raises(delivery.ArtifactError):
        load_model(model)


def test_fitted_structure(release):
    for issue in ["names", "impute", "orientation", "selector", "subset", "metrics"]:
        bad = copy.deepcopy(release)
        pre = bad["pipeline"]["preprocess"]
        if issue == "names":
            pre.feature_names_in_ = pre.feature_names_in_[::-1]
        if issue == "impute":
            pre.named_transformers_["numeric"][0].strategy = "mean"
        if issue == "orientation":
            bad["pipeline"]["model"].classes_ = np.array([1, 0])
        if issue == "selector":
            pre.transformers_[0][2].reverse()
        if issue == "subset":
            bad.update(manifest(["age"]))
            bad["metrics"].update(manifest(["age"]))
        if issue == "metrics":
            bad["metrics"]["feature_columns"] = ["age"]
        with pytest.raises(ValueError):
            validate_bundle(bad)


def test_generated_bridge_and_feature_dispositions():
    from pathlib import Path

    from vent_trauma_tool.export_sql import render
    from vent_trauma_tool.schema import fields

    path = Path(__file__).resolve().parents[1] / "sql" / "approved_transfer_v3_export.sql"
    sql = path.read_text()
    assert sql == render()
    assert "transfer_v3" in sql and "landmark_v2_core" in sql
    assert "m.is_holdout" in sql and "a.t IS DISTINCT FROM f.prediction_time" in sql
    assert "physionet-data" not in sql and "CREATE " not in sql
    specs = fields(ALLOWED_FEATURES)
    assert sum(f["kind"] == "binary" for f in specs) == 5
    assert sum(f["kind"] == "categorical" for f in specs) == 2
    for f in specs:
        assert f"f.{f['name']}" in sql
        assert (
            f"'{f['name']}' AS feature, '{f['kind']}' AS kind, '{f['window']}' AS feature_window" in sql
        )


def test_parquet_and_predictor_only_csv(rows, tmp_path, release):
    raw = rows[list(ALLOWED_FEATURES)].iloc[:4]
    raw.to_parquet(tmp_path / "x.parquet", index=False)
    raw.to_csv(tmp_path / "x.csv", index=False)
    path = tmp_path / "trauma_vent_model.pkl"
    for file in ("x.csv", "x.parquet"):
        actual = predict_table(path, tmp_path / file)[PROBABILITY]
        np.testing.assert_allclose(actual, predict(release, raw), rtol=0, atol=TOL)


def test_remote_config_cannot_fall_back_to_valid_mount(release, tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_MODEL_URL", "")
    with patch.object(delivery.pickle, "load") as reader:
        with pytest.raises(delivery.ArtifactError):
            delivery.load_artifacts(tmp_path)
        with pytest.raises(delivery.ArtifactError):
            load_model(tmp_path / "trauma_vent_model.pkl")
        reader.assert_not_called()


def test_unversioned_and_truncated_bundle_refused(release, tmp_path):
    model = tmp_path / "trauma_vent_model.pkl"
    original = model.read_bytes()
    for blob in (
        original[:100],
        pickle.dumps({k: release[k] for k in ("feature_columns", "target", "metrics", "pipeline")}),
    ):
        model.write_bytes(blob)
        with pytest.raises(delivery.ArtifactError):
            load_model(model)


def test_single_category_or_numeric_model(rows, tmp_path):
    path, model = tmp_path / "x.csv", tmp_path / "model.pkl"
    for active in ["gender", "ph_last_6h"]:
        limited = rows.copy()
        for col in ALLOWED_FEATURES:
            if col != active:
                limited[col] = np.nan
        limited.to_csv(path, index=False)
        train_model(path, model)
        fitted = load_model(model)
        assert fitted["feature_columns"] == [active]
        case = {active: rows.loc[1, active]}
        assert probability(fitted, case) == pytest.approx(reference(fitted, case), abs=TOL)
