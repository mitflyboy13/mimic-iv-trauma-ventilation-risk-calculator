"""Exercise actual UI handlers and full-precision results with a temporary release."""

import hashlib
import json
import os
import secrets
import threading
from contextlib import contextmanager
from pathlib import Path

import pytest
from test_modeling import REPRO, TOL, reference

import web_server as web
from vent_trauma_tool import deployment, inference
from vent_trauma_tool.schema import ALLOWED_FEATURES, PROBABILITY

ROOT = Path(__file__).resolve().parents[1]


def test_private_transport_and_http(release, tmp_path, monkeypatch):
    from http.client import HTTPConnection

    files = {}
    for key in ("MODEL", "METRICS"):
        files[key] = (tmp_path / deployment.FILES[key][0]).read_bytes()
        monkeypatch.setenv(f"ARTIFACT_{key}_URL", "https://private.example/" + key)
        monkeypatch.setenv(f"ARTIFACT_{key}_SHA256", hashlib.sha256(files[key]).hexdigest())
    monkeypatch.setattr(deployment, "download", lambda url, limit: files[url.split("/")[-1]])
    with server(tmp_path, monkeypatch) as origin:
        conn = HTTPConnection(origin.removeprefix("http://"), timeout=5)

        def request(route, payload=None, headers=None):
            body = payload if isinstance(payload, str) else json.dumps(payload)
            conn.request(
                "POST" if payload is not None else "GET",
                "/api/" + route,
                body if payload is not None else None,
                {"Content-Type": "application/json", **(headers or {})},
            )
            response = conn.getresponse()
            return response.status, dict(response.getheaders()), json.loads(response.read())

        try:
            status, headers, _ = request(
                "login", {"username": "reviewer", "password": os.environ["MIMIC_BOOTSTRAP_PASSWORD"]}
            )
            assert status == 200
            auth = {"Cookie": headers["Set-Cookie"].split(";")[0]}
            auth["X-CSRF-Token"] = request("csrf", headers=auth)[2]["csrfToken"]
            card = request("model-card", headers=auth)[2]
            assert [field["name"] for field in card["predictors"]] == list(ALLOWED_FEATURES)
            assert request("calculate", REPRO, dict(auth, **{"X-Predictor-Schema": "old"}))[0] == 400
            auth["X-Predictor-Schema"] = card["schema_sha256"]
            for payload in [
                REPRO,
                dict(REPRO, low_support_proxy=0, gender="UNSEEN"),
                dict(REPRO, ph_last_6h=None),
                dict(REPRO, lactate_max_24h=0),
            ]:
                status, _, result = request("calculate", payload, auth)
                assert status == 200
                assert result[PROBABILITY] == pytest.approx(reference(release, payload), abs=TOL)
            for bad in [
                {},
                {"age": "oops"},
                {"hospital_los_days": 1},
                {"sbt_mode_proxy": 2},
                '{"age":1,"age":2}',
                '{"age":NaN}',
                '{"age":1e999}',
            ]:
                assert request("calculate", bad, auth)[0] == 400
            monkeypatch.setenv("ARTIFACT_METRICS_SHA256", "0" * 64)
            assert not web.initialize_model()
            assert request("ready")[0] == 503
            assert request("calculate", REPRO, auth)[0] == 503
        finally:
            conn.close()


@contextmanager
def server(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "DB_PATH", tmp_path / "auth.sqlite3")
    monkeypatch.setattr(web, "_AUTH_CONFIG", web.AuthConfig())
    monkeypatch.setenv("MIMIC_BOOTSTRAP_USERNAME", "reviewer")
    monkeypatch.setenv("MIMIC_BOOTSTRAP_PASSWORD", secrets.token_urlsafe(24))
    httpd = web.ThreadingHTTPServer(("127.0.0.1", 0), web.CalculatorHandler)
    with httpd:
        web.initialize_auth(*httpd.server_address, insecure_local_http=True)
        assert web.initialize_model()
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            yield "http://127.0.0.1:" + str(httpd.server_port)
        finally:
            httpd.shutdown()
            thread.join()


def test_streamlit_widgets(release, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    actual = []
    score = inference.probability

    def observe(bundle, values):
        actual.append(score(bundle, values))
        return actual[-1]

    monkeypatch.setattr(inference, "probability", observe)
    app = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=25).run()
    assert not app.exception and not app.error
    assert len(app.text_input) + len(app.selectbox) == 33
    assert all(x.value == "" for x in [*app.text_input, *app.selectbox])
    for name, val in REPRO.items():
        app.text_input(key=name).set_value(str(val))
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert actual[-1] == pytest.approx(reference(release, REPRO), abs=TOL)
    assert app.metric[0].value == f"{actual[-1]:.1%}"
    app.text_input(key="rsbi_proxy_last_6h").set_value("74.25")
    app.selectbox(key="low_support_proxy").select("0")
    app.button[0].click().run()
    assert actual[-1] == pytest.approx(
        reference(release, dict(REPRO, rsbi_proxy_last_6h=74.25, low_support_proxy=0)), abs=TOL
    )
    (tmp_path / "metrics.json").write_text("{}")
    app.run()
    assert app.error and not app.button and not app.exception


@pytest.mark.browser
def test_browser_form(release, tmp_path, monkeypatch):
    from playwright.sync_api import sync_playwright

    with server(tmp_path, monkeypatch) as origin, sync_playwright() as pw:
        path = os.environ.get("CHROMIUM_PATH")
        browser = pw.chromium.launch(executable_path=path, headless=True)
        try:
            page = browser.new_page()
            page.set_default_timeout(8000)
            page.goto(origin)
            page.fill("[name=username]", "reviewer")
            page.fill("[name=password]", os.environ["MIMIC_BOOTSTRAP_PASSWORD"])
            page.click("#login-form button")
            page.wait_for_selector("[name=ph_last_6h]")
            controls = page.locator("#predictors [name]")
            assert controls.count() == 33
            assert controls.evaluate_all("xs => xs.every(x => x.value === '')")
            for name, value in REPRO.items():
                page.fill(f"[name={name}]", str(value))
            for extra in ({}, {"low_support_proxy": 0, "rsbi_proxy_last_6h": 74.25}):
                if extra:
                    page.select_option("[name=low_support_proxy]", "0")
                    page.fill("[name=rsbi_proxy_last_6h]", "74.25")
                with page.expect_response("**/api/calculate") as response:
                    page.click("#calculator-form [type=submit]")
                result = response.value
                assert result.status == 200
                assert result.request.post_data_json["age"] is None
                assert result.json()[PROBABILITY] == pytest.approx(
                    reference(release, dict(REPRO, **extra)), abs=TOL
                )
            page.click("#reset-button")
            assert page.locator("#risk-percent").inner_text() == "--"
            assert controls.evaluate_all("xs => xs.every(x => x.value === '')")
        finally:
            browser.close()
