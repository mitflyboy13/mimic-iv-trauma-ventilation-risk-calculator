"""Explicitly isolated, fictitious demo only. No trained model imports."""
from __future__ import annotations

from typing import Any

DEMO_DEFAULTS: dict[str, Any] = {
    "age": 55.0,
    "gender": "M",
    "race": "UNKNOWN",
    "admission_type": "EW EMER.",
    "icu_los_days": 4.0,
    "invasive_vent_duration_hours": 72.0,
    "head_neck_ais": 0.0,
    "spine_ais": 0.0,
    "chest_ais": 2.0,
    "abdomen_pelvis_ais": 0.0,
    "extremity_ais": 0.0,
    "external_burn_ais": 0.0,
    "max_ais": 2.0,
    "severe_ais_region_count": 0,
    "iss_proxy": 4.0,
    "tbi_flag": 0,
    "spine_flag": 0,
    "thoracic_trauma_flag": 1,
    "abdominal_pelvic_trauma_flag": 0,
    "extremity_trauma_flag": 0,
    "burn_flag": 0,
    "injury_body_region_count": 1,
    "polytrauma_proxy": 0,
    "gcs_min_24h": 11.0,
    "sofa_before_liberation": 6.0,
    "oasis": 32.0,
    "charlson_comorbidity_index": 2.0,
    "pao2fio2_last_6h": 230.0,
    "fio2_last_6h": 40.0,
    "peep_last_6h": 5.0,
    "rsbi_proxy_last_6h": 75.0,
    "vasopressor_any_24h": 0,
    "suspected_infection_flag": 0,
    "sedative_proxy_any_24h": 0,
    "sbt_mode_proxy": 1,
    "low_support_proxy": 1,
}


def calculate_heuristic(features: dict[str, Any]) -> float:
    score = 0.45
    score += 0.16 if as_float(features, "pao2fio2_last_6h") >= 200 else -0.10
    score += 0.12 if as_float(features, "peep_last_6h") <= 8 else -0.12
    score += 0.10 if as_float(features, "fio2_last_6h") <= 50 else -0.14
    score += 0.12 if as_float(features, "rsbi_proxy_last_6h") <= 105 else -0.14
    score += 0.11 if as_int(features, "low_support_proxy") else -0.08
    score += 0.09 if as_int(features, "sbt_mode_proxy") else -0.06
    score += 0.08 if as_float(features, "gcs_min_24h") >= 10 else -0.10
    score -= 0.05 * as_int(features, "vasopressor_any_24h")
    score -= 0.05 * as_int(features, "suspected_infection_flag")
    score -= 0.04 * as_int(features, "sedative_proxy_any_24h")
    score -= 0.04 if as_float(features, "sofa_before_liberation") >= 8 else 0
    score -= 0.04 if as_int(features, "polytrauma_proxy") else 0
    score -= 0.03 if as_float(features, "max_ais") >= 3 else 0
    score -= 0.04 if as_float(features, "max_ais") >= 4 else 0
    score -= 0.03 * as_int(features, "severe_ais_region_count")
    score -= 0.04 if as_float(features, "head_neck_ais") >= 3 and as_float(features, "gcs_min_24h") < 10 else 0
    return max(0.05, min(0.95, score))


def as_float(features: dict[str, Any], key: str) -> float:
    try:
        return float(features.get(key, DEMO_DEFAULTS.get(key, 0.0)))
    except (TypeError, ValueError):
        return float(DEMO_DEFAULTS.get(key, 0.0))


def as_int(features: dict[str, Any], key: str) -> int:
    return int(round(as_float(features, key)))


def normalize_features(payload: dict[str, Any]) -> dict[str, Any]:
    features = dict(DEMO_DEFAULTS)
    for key in DEMO_DEFAULTS:
        if key in payload:
            features[key] = payload[key]

    ais_keys = [
        "head_neck_ais",
        "spine_ais",
        "chest_ais",
        "abdomen_pelvis_ais",
        "extremity_ais",
        "external_burn_ais",
    ]
    ais_values = [max(0.0, min(6.0, as_float(features, key))) for key in ais_keys]
    for key, value in zip(ais_keys, ais_values):
        features[key] = value
    sorted_ais = sorted(ais_values, reverse=True)
    features["max_ais"] = sorted_ais[0] if sorted_ais else 0.0
    features["iss_proxy"] = sum(value * value for value in sorted_ais[:3])
    features["severe_ais_region_count"] = sum(1 for value in ais_values if value >= 3)
    features["tbi_flag"] = 1 if features["head_neck_ais"] > 0 else as_int(features, "tbi_flag")
    features["spine_flag"] = 1 if features["spine_ais"] > 0 else as_int(features, "spine_flag")
    features["thoracic_trauma_flag"] = 1 if features["chest_ais"] > 0 else as_int(features, "thoracic_trauma_flag")
    features["abdominal_pelvic_trauma_flag"] = 1 if features["abdomen_pelvis_ais"] > 0 else as_int(features, "abdominal_pelvic_trauma_flag")
    features["extremity_trauma_flag"] = 1 if features["extremity_ais"] > 0 else as_int(features, "extremity_trauma_flag")
    features["burn_flag"] = 1 if features["external_burn_ais"] > 0 else as_int(features, "burn_flag")

    injury_keys = [
        "tbi_flag",
        "spine_flag",
        "thoracic_trauma_flag",
        "abdominal_pelvic_trauma_flag",
        "extremity_trauma_flag",
        "burn_flag",
    ]
    region_count = sum(as_int(features, key) for key in injury_keys)
    features["injury_body_region_count"] = region_count
    features["polytrauma_proxy"] = 1 if region_count >= 2 else 0
    return features


def demo_probability(payload):
    if set(payload) - set(DEMO_DEFAULTS):
        raise ValueError("Unsupported demo field.")
    return calculate_heuristic(normalize_features(payload))
