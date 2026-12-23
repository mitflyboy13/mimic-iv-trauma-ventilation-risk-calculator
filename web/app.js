const state = {
  csrfToken: "",
};

const loginView = document.querySelector("#login-view");
const calculatorView = document.querySelector("#calculator-view");
const loginForm = document.querySelector("#login-form");
const calculatorForm = document.querySelector("#calculator-form");
const loginError = document.querySelector("#login-error");
const calculatorError = document.querySelector("#calculator-error");
const currentUser = document.querySelector("#current-user");
const logoutButton = document.querySelector("#logout-button");
const riskPercent = document.querySelector("#risk-percent");
const riskLabel = document.querySelector("#risk-label");
const modelSource = document.querySelector("#model-source");
const meterRing = document.querySelector("#meter-ring");
const riskDetails = document.querySelector("#risk-details");
const modelTrainingStatus = document.querySelector("#model-training-status");
const modelType = document.querySelector("#model-type");
const modelTarget = document.querySelector("#model-target");
const modelAuroc = document.querySelector("#model-auroc");
const modelAuprc = document.querySelector("#model-auprc");
const modelF1 = document.querySelector("#model-f1");
const rocCurve = document.querySelector("#roc-curve");
const prCurve = document.querySelector("#pr-curve");
const shapSummary = document.querySelector("#shap-summary");

function escapeHtml(value) {
  const span = document.createElement("span");
  span.textContent = String(value ?? "");
  return span.innerHTML;
}

function wait(ms) {
  return new Promise((resolve) => {
    window.setTimeout(resolve, ms);
  });
}

async function api(path, options = {}) {
  const headers = {
    "Accept": "application/json",
    ...(options.body ? {"Content-Type": "application/json"} : {}),
    ...(state.csrfToken ? {"X-CSRF-Token": state.csrfToken} : {}),
    ...(options.headers || {}),
  };

  for (let attempt = 0; attempt < 3; attempt += 1) {
    let response;
    let payload = {};
    let rawText = "";

    try {
      response = await fetch(path, {
        credentials: "same-origin",
        ...options,
        headers,
      });
    } catch (error) {
      if (attempt < 2) {
        await wait(1500 * (attempt + 1));
        continue;
      }
      throw new Error("Network request failed. Please refresh and try again.");
    }

    const contentType = response.headers.get("content-type") || "";
    if (contentType.includes("application/json")) {
      payload = await response.json().catch(() => ({}));
    } else {
      rawText = await response.text().catch(() => "");
    }

    if (response.ok) {
      return payload;
    }

    if (attempt < 2 && [404, 502, 503, 504].includes(response.status) && !payload.model_required) {
      await wait(1500 * (attempt + 1));
      continue;
    }

    const fallback = rawText.trim().replace(/\s+/g, " ").slice(0, 140);
    throw new Error(payload.error || fallback || `Request failed (${response.status})`);
  }

  throw new Error("Request failed. Please refresh and try again.");
}

async function refreshCsrf() {
  const payload = await api("/api/csrf");
  state.csrfToken = payload.csrfToken;
}

function showCalculator(user) {
  loginView.classList.add("hidden");
  calculatorView.classList.remove("hidden");
  currentUser.textContent = user.username;
  loadModelCard();
}

function showLogin() {
  state.csrfToken = "";
  renderModelCard({shap: {}});
  riskPercent.textContent = "--";
  riskLabel.textContent = "Awaiting calculation";
  modelSource.textContent = "";
  riskDetails.replaceChildren();
  meterRing.style.background = "";
  calculatorForm.reset();
  calculatorView.classList.add("hidden");
  loginView.classList.remove("hidden");
  currentUser.textContent = "";
}

const submit = calculatorForm.querySelector('[type="submit"]');
const controls = document.querySelector("#predictors");
let revision = 0;

function clearResult() {
  revision++;
  riskPercent.textContent = "--";
  riskLabel.textContent = "Awaiting calculation";
  riskDetails.replaceChildren();
  modelSource.textContent = "";
  meterRing.style.background = "";
  calculatorError.textContent = "";
}
calculatorForm.addEventListener("input", clearResult);
calculatorForm.addEventListener("reset", clearResult);

function renderInputs(card) {
  clearResult();
  controls.replaceChildren();
  state.schema = card.schema_sha256;
  submit.disabled = !card.predictors?.length;
  document.querySelector("#contract").textContent = card.schema_sha256
    ? [card.feature_schema_version, card.endpoint_version, card.feature_count + " fitted predictors"].join(" · ") : "";
  document.querySelector("#input-note").textContent = card.demo_mode
    ? "Fictitious demonstration. Blank fields use illustrative demo values."
    : "Use observations available before the landmark. Leave unknown values blank for training-based imputation. Use arterial specimens for blood gases and lactate.";
  const groups = new Map();
  for (const {name, kind, unit, window: period} of card.predictors || []) {
    const section = {last_6h: "Last 6 hours", prior_24h: "Last 24 hours", baseline: "At the landmark"}[period];
    if (!groups.has(section)) {
      const box = document.createElement("fieldset");
      const legend = document.createElement("legend");
      legend.textContent = section;
      box.append(legend);
      controls.append(box);
      groups.set(section, box);
    }
    const label = document.createElement("label");
    label.textContent = name.replaceAll("_", " ") + (unit ? " (" + unit + ")" : "");
    const input = document.createElement(kind === "binary" ? "select" : "input");
    input.name = name;
    if (kind === "binary") {
      input.add(new Option("Unknown", ""));
      input.add(new Option("No", "0"));
      input.add(new Option("Yes", "1"));
    } else if (kind === "continuous") {
      input.type = "number";
      input.step = "any";
    } else {
      input.placeholder = "Exact source category";
    }
    label.append(input);
    groups.get(section).append(label);
  }
}

function readForm() {
  const payload = {};
  for (const [key, value] of new FormData(calculatorForm)) {
    // Preserve decimal strings and 0. Only the shared server parser converts values.
    payload[key] = value.trim() || null;
  }
  return payload;
}

function riskClass(probability) {
  if (probability >= 0.75) return "Higher liberation success likelihood";
  if (probability >= 0.45) return "Intermediate liberation success likelihood";
  return "Lower liberation success likelihood";
}

function renderResult(result) {
  const probability = result.liberation_success_probability_48h;
  const percent = Math.round(probability * 100);
  riskPercent.textContent = `${percent}%`;
  riskLabel.textContent = riskClass(probability);
  modelSource.textContent = result.model_source;
  meterRing.style.background = `conic-gradient(${result.color} ${percent * 3.6}deg, #e1e9e6 0deg)`;
  riskDetails.innerHTML = `
    <div><dt>Risk class</dt><dd>${riskClass(probability)}</dd></div>
    <div><dt>Predicted composite failure</dt><dd>${Math.round((1 - probability) * 100)}%</dd></div>
    <div><dt>Outcome window</dt><dd>48 hours</dd></div>
    <div><dt>Decision time</dt><dd>Before liberation</dd></div>
  `;
}

function formatMetric(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "Pending";
  return Number(value).toFixed(3);
}

function metricSource(modelCard) {
  return modelCard?.metrics?.test || modelCard?.metrics || {};
}

function svgCurve(points, xLabel, yLabel) {
  if (!points || points.length < 2) {
    return `<div class="empty-curve">Pending trained-model metrics</div>`;
  }
  const width = 280;
  const height = 180;
  const pad = 34;
  const xScale = (x) => pad + Math.max(0, Math.min(1, x)) * (width - 2 * pad);
  const yScale = (y) => height - pad - Math.max(0, Math.min(1, y)) * (height - 2 * pad);
  const path = points.map(([x, y], index) => `${index === 0 ? "M" : "L"} ${xScale(x).toFixed(1)} ${yScale(y).toFixed(1)}`).join(" ");
  return `
    <svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${yLabel} by ${xLabel}">
      <path class="axis" d="M ${pad} ${pad} L ${pad} ${height - pad} L ${width - pad} ${height - pad}"></path>
      <path class="baseline" d="M ${pad} ${height - pad} L ${width - pad} ${pad}"></path>
      <path class="curve-line" d="${path}"></path>
      <text x="${width / 2}" y="${height - 6}" text-anchor="middle">${xLabel}</text>
      <text x="13" y="${height / 2}" text-anchor="middle" transform="rotate(-90 13 ${height / 2})">${yLabel}</text>
    </svg>
  `;
}

function renderRocCurve(metrics) {
  const curve = metrics?.roc_curve;
  const fpr = curve?.false_positive_rate || [];
  const tpr = curve?.true_positive_rate || [];
  const points = fpr.map((x, index) => [Number(x), Number(tpr[index])]);
  rocCurve.innerHTML = svgCurve(points, "False positive rate", "True positive rate");
}

function renderPrCurve(metrics) {
  const curve = metrics?.precision_recall_curve;
  const recall = curve?.recall || [];
  const precision = curve?.precision || [];
  const points = recall.map((x, index) => [Number(x), Number(precision[index])]);
  prCurve.innerHTML = svgCurve(points, "Recall", "Precision");
}

function renderShap(modelCard) {
  const shap = modelCard.shap || {};
  if (Array.isArray(shap.features) && shap.features.length) {
    const maxValue = Math.max(...shap.features.map((item) => Math.abs(Number(item.mean_abs_shap || 0))), 0.001);
    shapSummary.innerHTML = shap.features.slice(0, 8).map((item) => {
      const value = Math.abs(Number(item.mean_abs_shap || 0));
      const width = Math.max(4, (value / maxValue) * 100);
      return `
        <div class="shap-row">
          <span>${escapeHtml(item.feature)}</span>
          <b data-width="${width.toFixed(1)}"></b>
          <em>${value.toFixed(3)}</em>
        </div>
      `;
    }).join("");
    shapSummary.querySelectorAll("[data-width]").forEach((bar) => {
      bar.style.width = `${bar.dataset.width}%`;
    });
    return;
  }
  const artifacts = modelCard.training_artifacts || [];
  if (artifacts.length) {
    shapSummary.innerHTML = `
      <p>${escapeHtml(shap.message)}</p>
      <ul>${artifacts.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ul>
    `;
    return;
  }
  const drivers = modelCard.heuristic_drivers || [];
  if (drivers.length) {
    shapSummary.innerHTML = `
      <p>${escapeHtml(shap.message)}</p>
      <ul>${drivers.map((item) => `<li><strong>${escapeHtml(item.feature)}</strong>: ${escapeHtml(item.direction)}</li>`).join("")}</ul>
    `;
    return;
  }
  shapSummary.innerHTML = `<p>${escapeHtml(shap.message || "SHAP summary is pending trained-model deployment.")}</p>`;
}

function renderModelCard(modelCard) {
  renderInputs(modelCard);
  const metrics = metricSource(modelCard);
  if (modelCard.deployed_trained_model) {
    modelTrainingStatus.textContent = "Trained model deployed";
  } else if (modelCard.model_required) {
    modelTrainingStatus.textContent = "Trained model required";
  } else {
    modelTrainingStatus.textContent = "Heuristic fallback";
  }
  modelTrainingStatus.classList.toggle("warning", !modelCard.deployed_trained_model);
  modelTrainingStatus.classList.toggle("danger", Boolean(modelCard.model_required));
  modelType.textContent = modelCard.model_type || "--";
  modelTarget.textContent = modelCard.prediction_target || "--";
  modelAuroc.textContent = formatMetric(metrics.roc_auc);
  modelAuprc.textContent = formatMetric(metrics.average_precision);
  modelF1.textContent = formatMetric(metrics.f1_score);
  renderRocCurve(metrics);
  renderPrCurve(metrics);
  renderShap(modelCard);
}

async function loadModelCard() {
  try {
    const modelCard = await api("/api/model-card");
    if (!calculatorView.classList.contains("hidden")) renderModelCard(modelCard);
  } catch (error) {
    modelTrainingStatus.textContent = "Unavailable";
    modelType.textContent = "Unable to load model evidence";
    shapSummary.textContent = error.message;
  }
}

loginForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  loginError.textContent = "";
  const formData = new FormData(loginForm);
  try {
    await refreshCsrf();
    const payload = await api("/api/login", {
      method: "POST",
      body: JSON.stringify({
        username: formData.get("username"),
        password: formData.get("password"),
      }),
    });
    await refreshCsrf();
    showCalculator(payload.user);
    loginForm.reset();
  } catch (error) {
    loginError.textContent = error.message;
  }
});

logoutButton.addEventListener("click", async () => {
  try {
    await api("/api/logout", {method: "POST", body: JSON.stringify({})});
  } finally {
    await refreshCsrf();
    showLogin();
  }
});

calculatorForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  calculatorError.textContent = "";
  try {
    const current = revision;
    const result = await api("/api/calculate", {
      headers: state.schema ? {"X-Predictor-Schema": state.schema} : {},
      method: "POST",
      body: JSON.stringify(readForm()),
    });
    if (current === revision) renderResult(result);
  } catch (error) {
    calculatorError.textContent = error.message;
  }
});

async function boot() {
  try {
    const config = await api("/api/config");
    document.querySelector("#demo-notice").classList.toggle("hidden", !config.demo_mode);
    await refreshCsrf();
    const payload = await api("/api/me");
    showCalculator(payload.user);
  } catch {
    showLogin();
  }
}

boot();
