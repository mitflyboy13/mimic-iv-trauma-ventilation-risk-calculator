# ICU Trauma Ventilator Liberation Prediction Tool

**Version 0.2.0** uses one predictor schema for training, batch prediction, the authenticated browser calculator and Streamlit. The target is 48-hour liberation success. This research prototype requires independent validation before clinical use.

- [Run the synthetic regression tests and review input handling](COMPATIBILITY.md#verify-locally-without-data)
- [Prepare a versioned Python release in an authorized environment](COMPATIBILITY.md#private-release-workflow)
- [Configure authentication and private artifact delivery](DEPLOYMENT.md)

## Upgrading an existing calculator

The [shared schema](src/vent_trauma_tool/schema.py) defines the 33 candidates in `landmark_v2_core`. The endpoint version is `transfer_v3`. Both interfaces use the fitted subset. Missing fields go to the fitted imputers. Supplied zeros remain zeros. A regression test checks the original pH, lactate and total respiratory rate example against the direct model prediction.

The [read-only export query](sql/approved_transfer_v3_export.sql) expects the reviewed transfer-aware extraction tables. It preserves their labels and patient-grouped split. The earlier extraction template and predictor dictionary are historical references and cannot produce a compatible release on their own. See [the earlier workflow](https://github.com/mitflyboy13/mimic-iv-trauma-ventilation-risk-calculator/blob/24b832b73622437eb43520298b4b315828c31451/README.md) for provenance.

Use a trusted, versioned model with its matching metrics. The restricted service rejects legacy bundles and requires a configured account. No patient data, trained model or credentials are included. The Streamlit interface is for private local review only.

## Quick verification

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[app,test]' -c tested-versions.txt
python -m playwright install chromium
python -m pytest -q
```

The suite uses synthetic data and mocked remote storage. Passing these tests establishes software compatibility for the tested pipeline. Model performance, calibration and follow-up completeness require separate evaluation.
