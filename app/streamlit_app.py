"""Single-row interface for a trusted local operator. Never accept a user-selected pickle."""

import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from vent_trauma_tool.deployment import ArtifactError, load_artifacts
from vent_trauma_tool.inference import probability
from vent_trauma_tool.schema import InputError, fields


def main():
    st.set_page_config(page_title="Trauma Ventilator Liberation", layout="wide")
    st.title("48-hour ventilator liberation success")
    st.caption(
        "Research only. Leave unknowns blank for fitted imputation. Use exact source categories and pre-landmark observations."
    )
    if os.environ.get("MIMIC_AUTH_MODE", "restricted") != "restricted":
        st.error("This interface requires restricted mode.")
        return
    try:
        bundle, metrics, _ = load_artifacts(Path(os.environ.get("ARTIFACT_DIR", ROOT / "artifacts")))
    except ArtifactError:
        st.error("No compatible approved release. Verify model, metrics and runtime.")
        return
    st.caption(
        f"{bundle['feature_schema_version']} · {bundle['endpoint_version']} · {len(bundle['feature_columns'])} predictors"
    )
    auc = metrics.get("test", {}).get("roc_auc")
    if auc is not None:
        st.sidebar.metric("Held-out ROC AUC", f"{auc:.3f}")
    values = {}
    with st.form("predict-" + bundle["schema_sha256"]):
        grid = st.columns(3)
        for i, field in enumerate(fields(bundle["feature_columns"])):
            name, unit = field["name"], field["unit"]
            with grid[i % 3]:
                if field["kind"] == "binary":
                    values[name] = st.selectbox(
                        name, ["", "0", "1"], key=name, format_func=lambda v: v or "Unknown"
                    )
                else:
                    label = f"{name} ({unit})" if unit else name
                    values[name] = st.text_input(label, key=name)
        submitted = st.form_submit_button("Predict")
    if submitted:
        try:
            p = probability(bundle, values)
        except InputError as exc:
            st.error(str(exc))
            return
        except Exception:
            st.error("Prediction unavailable. Check model compatibility.")
            return
        st.metric("48-hour liberation success probability", f"{p:.1%}")
        st.progress(p)


if __name__ == "__main__":
    main()
