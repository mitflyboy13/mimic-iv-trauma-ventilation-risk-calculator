"""Landmark predictors and conversion rules shared by every Python entry point."""

from __future__ import annotations

import hashlib
import json
import math
import numbers
import re

import numpy as np
import pandas as pd

TARGET_COLUMN = "liberation_success_48h"
SCHEMA_COLUMN = "feature_schema_version"
SCHEMA_VERSION = "landmark_v2_core"
CATEGORICAL_FEATURES = ("gender", "admission_type")
ALLOWED_FEATURES = (
    "age",
    "gender",
    "admission_type",
    "elapsed_icu_hours",
    "elapsed_hospital_hours",
    "hours_since_first_documented_ett",
    "fio2_last_6h",
    "peep_last_6h",
    "respiratory_rate_set_last_6h",
    "respiratory_rate_total_last_6h",
    "tidal_volume_observed_last_6h",
    "plateau_pressure_last_6h",
    "gcs_last_6h",
    "rsbi_proxy_last_6h",
    "driving_pressure_proxy_last_6h",
    "compliance_proxy_last_6h",
    "low_support_proxy",
    "sbt_mode_proxy",
    "respiratory_rate_total_max_24h",
    "gcs_min_24h",
    "map_min_24h",
    "spo2_min_24h",
    "heart_rate_max_24h",
    "ph_last_6h",
    "pao2_last_6h",
    "paco2_last_6h",
    "bicarbonate_last_6h",
    "pao2fio2_last_6h",
    "lactate_max_24h",
    "so2_min_24h",
    "recorded_vasopressor_start_24h",
    "recorded_sedative_start_24h",
    "recorded_opioid_start_24h",
)
BINARY_FEATURES = (
    "low_support_proxy",
    "sbt_mode_proxy",
    "recorded_vasopressor_start_24h",
    "recorded_sedative_start_24h",
    "recorded_opioid_start_24h",
)
IDENTIFIER_COLUMNS = {"subject_id", "hadm_id", "stay_id"}
ENDPOINT_VERSION = "transfer_v3"
BUNDLE_VERSION = "vent_trauma_sklearn_v1"
PROBABILITY = "liberation_success_probability_48h"
METADATA = IDENTIFIER_COLUMNS | {
    SCHEMA_COLUMN,
    "endpoint_version",
    "prediction_time",
    "is_holdout",
    "split_group",
    TARGET_COLUMN,
}
UNITS = {
    "age": "years",
    "elapsed_icu_hours": "h",
    "elapsed_hospital_hours": "h",
    "hours_since_first_documented_ett": "h",
    "fio2_last_6h": "%",
    "peep_last_6h": "cmH₂O",
    "respiratory_rate_set_last_6h": "breaths/min",
    "respiratory_rate_total_last_6h": "breaths/min",
    "tidal_volume_observed_last_6h": "mL",
    "plateau_pressure_last_6h": "cmH₂O",
    "rsbi_proxy_last_6h": "breaths/min/L",
    "driving_pressure_proxy_last_6h": "cmH₂O",
    "compliance_proxy_last_6h": "mL/cmH₂O",
    "respiratory_rate_total_max_24h": "breaths/min",
    "map_min_24h": "mmHg",
    "spo2_min_24h": "%",
    "heart_rate_max_24h": "beats/min",
    "pao2_last_6h": "mmHg",
    "paco2_last_6h": "mmHg",
    "bicarbonate_last_6h": "mEq/L",
    "pao2fio2_last_6h": "mmHg",
    "lactate_max_24h": "mmol/L",
    "so2_min_24h": "%",
}


class InputError(ValueError):
    """Only messages safe to return to a caller. Never include submitted values."""


def kind(name):
    if name in CATEGORICAL_FEATURES:
        return "categorical"
    return "binary" if name in BINARY_FEATURES else "continuous"


def window(name):
    if name.endswith("_6h") or name in ("low_support_proxy", "sbt_mode_proxy"):
        return "last_6h"
    if name.endswith("_24h"):
        return "prior_24h"
    return "baseline"


def fields(columns):
    return [{"name": n, "kind": kind(n), "unit": UNITS.get(n, ""), "window": window(n)} for n in columns]


def manifest(columns):
    """A canonical ordered subset is allowed only after training-only null removal."""
    if (
        not isinstance(columns, list)
        or not columns
        or columns != [n for n in ALLOWED_FEATURES if n in columns]
    ):
        raise ValueError("Unsupported, duplicate, empty or out-of-order predictor list.")
    spec = {
        "bundle_version": BUNDLE_VERSION,
        SCHEMA_COLUMN: SCHEMA_VERSION,
        "endpoint_version": ENDPOINT_VERSION,
        "target": TARGET_COLUMN,
        "positive_class": 1,
        "feature_columns": list(columns),
        "n_features": len(columns),
        "dropped_all_missing_train": [n for n in ALLOWED_FEATURES if n not in columns],
        "preprocessing": {
            "numeric": "median+standard",
            "binary": "median+standard",
            "categorical": "most_frequent+onehot_ignore_unknown",
            "missing": "absent/null/blank/native_nan",
        },
    }
    raw = json.dumps([spec, fields(ALLOWED_FEATURES)], sort_keys=True, separators=(",", ":"))
    spec["schema_sha256"] = hashlib.sha256(raw.encode()).hexdigest()
    return spec


def check_versions(frame, required=False):
    for key, value in ((SCHEMA_COLUMN, SCHEMA_VERSION), ("endpoint_version", ENDPOINT_VERSION)):
        if key in frame:
            if not frame[key].eq(value).fillna(False).all():
                raise InputError("Incompatible " + key + ".")
        elif required:
            raise InputError("Missing " + key + ". Use the reviewed extraction.")


_DECIMAL = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")


def _value(name, value):
    if value is None or value is pd.NA or (isinstance(value, (float, np.floating)) and np.isnan(value)):
        return np.nan
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return np.nan
    if name in CATEGORICAL_FEATURES:
        if not isinstance(value, str):
            raise InputError(f"Expected text for {name}.")
        return value
    if isinstance(value, (bool, np.bool_)) and name in BINARY_FEATURES:
        return float(value)
    if isinstance(value, (bool, np.bool_)) or not (
        isinstance(value, numbers.Real) or (isinstance(value, str) and _DECIMAL.fullmatch(value))
    ):
        raise InputError(f"Expected a number for {name}.")
    try:
        x = float(value)
    except (OverflowError, ValueError):
        raise InputError(f"Invalid number for {name}.") from None
    if not math.isfinite(x):
        raise InputError(f"Nonfinite value for {name}.")
    if name in BINARY_FEATURES and x not in (0, 1):
        raise InputError(f"Expected 0 or 1 for {name}.")
    return x


def feature_frame(data, columns, *, training=False):
    """Select by name, supply missing values and preserve a stable dtype even for one blank row."""
    manifest(columns)
    if isinstance(data, dict):
        if set(data) - set(columns):
            raise InputError("Unexpected or inactive predictor. Check the model card.")
        data = pd.DataFrame([data], dtype=object)
    if not isinstance(data, pd.DataFrame) or not data.columns.is_unique or len(data) == 0:
        raise InputError("Expected nonempty rows with unique column names.")
    if not training:
        check_versions(data)
        if set(data) - set(columns) - METADATA:
            raise InputError("Unexpected or inactive predictor. Check the model card.")
    frame = pd.DataFrame(index=data.index)
    for name in columns:
        raw = data[name] if name in data else [None] * len(data)
        dtype = object if name in CATEGORICAL_FEATURES else "float64"
        frame[name] = pd.Series([_value(name, x) for x in raw], index=data.index, dtype=dtype)
    if not training and frame.isna().all(axis=1).any():
        raise InputError("Supply at least one observed model predictor per row.")
    return frame
