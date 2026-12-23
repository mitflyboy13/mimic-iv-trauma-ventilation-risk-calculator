# Trauma ventilation calculator • prediction compatibility

**23 December 2026 · Python release format vent_trauma_sklearn_v1**

Use this package in a new private folder. It includes the Python trainer, batch CLI, authenticated web app, Streamlit app, runtime artifact loader, an optional export query, and synthetic tests. No records, accounts, tokens or fitted models are included. Research software only.

## Verify locally without data

From the folder containing pyproject.toml, on macOS or Linux with Python 3.12, run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[app,test]' -c tested-versions.txt
python -m playwright install chromium
python -m pytest -q
```

The browser test can use an existing Chromium executable via CHROMIUM_PATH. Without a browser, run `python -m pytest -q -m 'not browser'`. The remaining tests still include login, CSRF, the HTTP API and Streamlit. Use `python -m pytest -q -k december_22` for the three-value reproduction. Installation may need internet access. Tests generate synthetic inputs in temporary directories, mock remote storage and use loopback HTTP only.

## What changed

The original web server selected only keys in FEATURE_DEFAULTS and silently filled other fitted columns with zero. The old browser coerced blank fields to zero, assumed categories and derived injury fields. Streamlit assigned fixed values and used substring checks that treated continuous RSBI as binary. The older deployment loader also used the web defaults as its compatibility list.

The authoritative definition is now in src/vent_trauma_tool/schema.py. Its 33 fields match the corrected December 22 landmark extraction. The two forms show only the fitted subset. The browser obtains typed controls from the authenticated model card. Streamlit uses the same definitions and accepts decimal text without widget rounding. Binary controls have unknown, 0 and 1 states. The Python service, CLI and both forms use the same raw-frame conversion and fitted pipeline. The demo heuristic remains isolated in demo.py and cannot run in restricted mode.

| Input | Trained-model behavior |
| --- | --- |
| Supplied decimal or numeric string, including 0 | Preserve its numeric value. No clipping, derived AIS fields or replacement with a default. |
| Omitted predictor, JSON null, empty or whitespace-only field, native missing value | Convert to NaN. Use the fitted median for continuous and binary fields and the fitted mode for categories. |
| Category absent from training | Apply the fitted encoder with unknown categories ignored. Preserve case. |
| Malformed number, infinity, nonbinary flag, duplicate header, unknown or inactive predictor, wholly blank request | Reject before scoring. The HTTP API returns 400 for invalid input. |
| Missing, stale, incompatible or corrupt release | No trained prediction. Restricted readiness and calculation return 503 on failed initialization. |

Use FiO2 in percent. Supply observations according to the corrected extraction definitions. A recorded medication start of zero is a documented negative under the extraction rules. Missing entry remains unknown. A low-support indicator and SBT mode are binary. RSBI, compliance and driving-pressure proxies are continuous. This software checks types and schema, not bedside plausibility or source timestamps. The API accepts partial records with at least one observed fitted predictor. That rule permits software testing and does not establish a clinically sufficient input set.

## Preserving study definitions

- Predictor version **landmark_v2_core** retains 33 candidate fields. Eligibility, the true 6-hour and 24-hour pre-landmark windows, record availability and permitted proxies remain upstream. Completed ICU or hospital stays, discharge diagnoses, label fields, identifiers and future information cannot enter the training matrix. Extra training columns are listed in metrics. Columns missing entirely in training are removed using training rows alone.
- Endpoint version **transfer_v3** is independent of the predictor version. The target is **liberation_success_48h**, with 1 indicating success. The calculator consumes adjudicated labels from the transfer-aware workflow. It cannot infer transfer, death timing, continued support, censoring or eligibility from predictor values. Never relabel an earlier same-stay export as transfer_v3.
- The optional sql/approved_transfer_v3_export.sql reads only reviewed outputs of 02_MIMIC_IV_48h.sql. It checks the extraction summary, predictor audit, membership counts and endpoint linkage. It carries endpoint_version from extraction_summary and is_holdout from split_membership because final_stay_cohort alone lacks them. It preserves the selected unit of analysis. It creates no tables and includes no source credentials. The query was checked offline only. Run solely within an authorized environment if needed. Regenerate with `python -m vent_trauma_tool.export_sql`.
- The Python trainer honors supplied membership, rejects patient overlap or single-class partitions, and otherwise uses a seeded patient-grouped split. Only permitted predictors reach the fitted transformations. It preserves the class-balanced logistic reference implementation, positive-class orientation, holdout Brier and log loss, ten fixed calibration bins, and a serialized-model Brier check. It fits no holdout calibrator, tunes no threshold and applies no postprocessing to the fitted probability. Class weighting can affect calibration. The separate calibration workflow remains unchanged. Clinical calibration and discrimination are unverified.
- BigQuery ML and scikit-learn are separate estimators. Their fitted coefficients and probabilities are not interchangeable. The parity tests concern one serialized Python pipeline. The older Mac pickle and unversioned bundles are deliberately rejected. A separately corrected or calibrated model needs a compatible, independently reviewed export with the final prediction behavior inside the pipeline. Do not copy metadata onto legacy weights.

## Private release workflow

For a future approved run, use a fresh private directory outside the repository. Supply a reviewed CSV or Parquet export containing both version fields, all 33 named predictors, subject_id, stay_id and the binary outcome. The supplied bridge also includes hadm_id, prediction_time and is_holdout. Preserve that membership when comparing with existing holdout analyses.

```bash
export ARTIFACT_DIR=/private/path/new-release
python -m vent_trauma_tool.cli train --input /private/path/reviewed.csv \
  --model-out "$ARTIFACT_DIR/trauma_vent_model.pkl"
python -m vent_trauma_tool.cli predict --model "$ARTIFACT_DIR/trauma_vent_model.pkl" \
  --input /private/path/predictors.csv --output /private/path/predictions.csv
```

The trainer writes metrics.json and holdout_calibration.csv beside the model. Use one release per directory. The batch CLI accepts predictor-only tables with optional identifier columns. Outcome, landmark or split-bearing evaluation exports require both version fields. Filter audit-only extras before prediction. The CSV retains identifiers in its output. Protect all input, model, evaluation and output files.

For an approved local review with ARTIFACT_DIR set, use `python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1` or follow DEPLOYMENT.md for authenticated loopback use. Streamlit is a private single-operator interface with no web-server login. It has no file upload or editable model path. Keep the service private. Do not use the demonstration mode to score a model.

## Release safeguards

A matching metrics.json is mandatory. The manifest records the ordered fitted subset, training-only omissions, preprocessing, outcome, positive class, feature and endpoint versions, schema SHA-256 and producing runtime. The loader checks the actual fitted transformer selectors, imputation strategies, scaling and encoding, feature names and count, classes, metrics equality, and finite normalized probabilities. Blank startup probes exercise the fitted imputers internally. The browser sends the schema fingerprint to detect a stale form. This fingerprint identifies the contract, not the model weights.

Only load trusted producer artifacts. Pickle executes code. Local mode trusts an operator-controlled directory. With remote delivery, all configured files must pass HTTPS, size and pinned digest checks before deserialization. A partial remote configuration cannot fall back to local files. The CLI requires a local path and rejects active remote settings. Web and Streamlit support verified delivery. Optional SHAP summaries are checked for conflicting release metadata when present. Verify provenance separately for summaries without metadata. Keep release URLs, hashes and credentials out of source control.
