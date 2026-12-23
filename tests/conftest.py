"""Temporary synthetic releases only. Ignore any host artifact configuration."""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from vent_trauma_tool.modeling import load_model, train_model
from vent_trauma_tool.schema import (
    ALLOWED_FEATURES,
    BINARY_FEATURES,
    ENDPOINT_VERSION,
    SCHEMA_COLUMN,
    SCHEMA_VERSION,
    TARGET_COLUMN,
)


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    for name in list(os.environ):
        if name.startswith(("ARTIFACT_", "MIMIC_")) or name in (
            "ALLOW_HEURISTIC_FALLBACK",
            "PUBLIC_ORIGIN",
            "COOKIE_SECURE",
            "AUTH_DB_PATH",
        ):
            monkeypatch.delenv(name)
    monkeypatch.setenv("ARTIFACT_DIR", str(tmp_path))
    import web_server as web

    for attr in ("_MODEL", "_METRICS", "_SHAP"):
        monkeypatch.setattr(web, attr, None)


@pytest.fixture
def rows():
    rng = np.random.default_rng(771)
    n = 120
    df = pd.DataFrame({c: rng.uniform(1, 10, n) for c in ALLOWED_FEATURES})
    for c in BINARY_FEATURES:
        df[c] = rng.integers(0, 2, n)
    df["gender"] = rng.choice(["F", "M"], n)
    df["admission_type"] = rng.choice(["EW EMER.", "URGENT"], n)
    df["age"] = rng.integers(18, 90, n)
    df["ph_last_6h"] = rng.normal(7.35, 0.08, n)
    df["lactate_max_24h"] = rng.uniform(0.5, 5, n)
    df["respiratory_rate_total_last_6h"] = rng.integers(10, 35, n)
    df["rsbi_proxy_last_6h"] = rng.uniform(45, 120, n)
    df["subject_id"] = np.arange(n) // 2 + 1
    df["stay_id"] = np.arange(n) + 110
    df["hadm_id"] = np.arange(n) + 201
    df["is_holdout"] = df.subject_id > 45
    df[SCHEMA_COLUMN] = SCHEMA_VERSION
    df["endpoint_version"] = ENDPOINT_VERSION
    df[TARGET_COLUMN] = (
        rng.normal(size=n)
        + (df.ph_last_6h - 7.35) * 12
        - (df.lactate_max_24h - 2.5) * 0.65
        - (df.respiratory_rate_total_last_6h - 22) * 0.12
        > 0
    ).astype(int)
    df.loc[::7, ["gender", "ph_last_6h"]] = None
    df.loc[::9, ["low_support_proxy", "age"]] = None
    return df


@pytest.fixture
def release(rows, tmp_path):
    source = tmp_path / "synthetic.csv"
    path = tmp_path / "trauma_vent_model.pkl"
    rows.to_csv(source, index=False)
    train_model(source, path)
    return load_model(path)
