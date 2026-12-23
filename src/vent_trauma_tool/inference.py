"""Contract checks and scoring for the fitted Python release."""

from __future__ import annotations

import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .schema import CATEGORICAL_FEATURES, InputError, feature_frame, manifest


def runtime():
    return {
        "python": ".".join(platform.python_version_tuple()[:2]),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
    }


def _require(condition):
    if not condition:
        raise ValueError("Incompatible model release. Rebuild using the matching schema and runtime.")


def validate_bundle(bundle):
    _require(isinstance(bundle, dict))
    columns = bundle.get("feature_columns")
    spec = manifest(columns)
    metrics = bundle.get("metrics")
    _require(isinstance(metrics, dict))
    for item in (bundle, metrics):
        _require(all(item.get(k) == v for k, v in spec.items()))
        _require(item.get("runtime") == runtime())
    pipe = bundle.get("pipeline")
    _require(isinstance(pipe, Pipeline) and list(pipe.named_steps) == ["preprocess", "model"])
    _require(list(getattr(pipe, "feature_names_in_", [])) == columns)
    _require(getattr(pipe, "n_features_in_", None) == len(columns))
    _require(
        list(getattr(pipe, "classes_", [])) == [0, 1] and callable(getattr(pipe, "predict_proba", None))
    )
    pre = pipe.named_steps["preprocess"]
    _require(isinstance(pre, ColumnTransformer) and pre.remainder == "drop")
    _require([t[0] for t in pre.transformers_] == ["numeric", "categorical"])
    for group, transform, names in pre.transformers_:
        cat = group == "categorical"
        expected = [c for c in columns if (c in CATEGORICAL_FEATURES) == cat]
        _require(list(names) == expected)
        if not expected:
            continue
        _require(
            isinstance(transform, Pipeline)
            and list(transform.named_steps) == ["impute", "onehot" if cat else "scale"]
        )
        imp, encoder = transform[0], transform[1]
        _require(
            isinstance(imp, SimpleImputer)
            and imp.strategy == ("most_frequent" if cat else "median")
            and np.isnan(imp.missing_values)
            and not imp.add_indicator
            and list(imp.feature_names_in_) == expected
            and len(imp.statistics_) == len(expected)
        )
        if cat:
            _require(
                all(isinstance(x, str) and x.strip() for x in imp.statistics_)
                and isinstance(encoder, OneHotEncoder)
                and encoder.handle_unknown == "ignore"
            )
        else:
            _require(
                np.isfinite(imp.statistics_).all()
                and isinstance(encoder, StandardScaler)
                and encoder.with_mean
                and encoder.with_std
            )
    return columns


def checked_probabilities(pipe, frame):
    """Validate the full two-class distribution before selecting P(success)."""
    _require(list(pipe.classes_) == [0, 1])
    p = np.asarray(pipe.predict_proba(frame), dtype=float)
    _require(
        p.shape == (len(frame), 2)
        and np.isfinite(p).all()
        and (p >= 0).all()
        and (p <= 1).all()
        and np.allclose(p.sum(axis=1), 1, atol=1e-8, rtol=0)
    )
    return p[:, 1]


def probe(bundle):
    columns = validate_bundle(bundle)
    # Exercise every learned imputer, without inventing a clinical baseline.
    blank = pd.DataFrame([{n: None for n in columns}])
    checked_probabilities(bundle["pipeline"], feature_frame(blank, columns, training=True))


def predict(bundle, data):
    columns = validate_bundle(bundle)
    frame = feature_frame(data, columns)
    return checked_probabilities(bundle["pipeline"], frame)


def probability(bundle, features):
    if not isinstance(features, dict):
        raise InputError("Expected a predictor object.")
    return float(predict(bundle, features)[0])
