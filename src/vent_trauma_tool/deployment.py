"""Runtime-only delivery of operator-approved artifacts; never log source URLs."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import pickle
import re
import warnings
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

from .inference import probability as probability
from .inference import probe

FILES = {
    "MODEL": ("trauma_vent_model.pkl", 256 * 1024 * 1024),
    "METRICS": ("metrics.json", 4 * 1024 * 1024),
    "SHAP": ("shap_summary.json", 4 * 1024 * 1024),
}


class ArtifactError(RuntimeError):
    """Contains only safe, operator-facing messages."""


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ArtifactError("Artifact redirects are disabled; use a direct HTTPS URL.")


def download(url: str, limit: int) -> bytes:
    try:
        parts = urlsplit(url)
        if (
            parts.scheme != "https"
            or not parts.hostname
            or parts.username
            or parts.password
            or parts.fragment
        ):
            raise ArtifactError("Artifact URL must be direct HTTPS without userinfo or fragment.")
        with build_opener(NoRedirect).open(url, timeout=30) as response:
            if response.status != 200:
                raise ArtifactError("Artifact server did not return HTTP 200.")
            content = response.read(limit + 1)
        if not content or len(content) > limit:
            raise ArtifactError("Artifact is empty or exceeds the size limit.")
        return content
    except ArtifactError:
        raise
    except Exception:
        raise ArtifactError(
            "Artifact download failed; check private URL, expiry, and connectivity."
        ) from None


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON field.")
    return result


def finite_number(raw):
    x = float(raw)
    if not math.isfinite(x):
        raise ValueError("Invalid JSON number.")
    return x


def read_json(content: bytes, label: str) -> dict:
    try:
        value = json.loads(
            content,
            object_pairs_hook=unique_object,
            parse_float=finite_number,
            parse_constant=finite_number,
        )
        if not isinstance(value, dict) or not value:
            raise ValueError()
        return value
    except Exception:
        raise ArtifactError(
            f"{label} must be a nonempty JSON object with finite JSON numbers."
        ) from None


def load_artifacts(local_dir: Path, env=None, *, model_name=None):
    """Verify every file before unpickling. Return one validated in-memory release.

    Pickle executes code: checksums establish integrity, NOT trust in the producer.
    No remote configuration means trusted local mount mode. Partial remote
    configuration never falls back to local or previously downloaded files.
    """
    env = os.environ if env is None else env
    remote = any(f"ARTIFACT_{key}_{suffix}" in env for key in FILES for suffix in ("URL", "SHA256"))
    if model_name is not None and (remote or Path(model_name).name != model_name):
        raise ArtifactError("Explicit local paths require local-only configuration.")
    contents = {}
    for key, (name, limit) in FILES.items():
        url, digest = env.get(f"ARTIFACT_{key}_URL"), env.get(f"ARTIFACT_{key}_SHA256")
        if remote:
            if key == "SHAP" and url is None and digest is None:
                continue
            if (
                not isinstance(url, str)
                or not url
                or not isinstance(digest, str)
                or not re.fullmatch(r"[0-9a-fA-F]{64}", digest)
            ):
                raise ArtifactError(
                    f"{key} requires both ARTIFACT_{key}_URL and a 64-hex ARTIFACT_{key}_SHA256."
                )
            content = download(url, limit)
            if hashlib.sha256(content).hexdigest() != digest.lower():
                raise ArtifactError(f"{key} SHA-256 mismatch; refusing to load release.")
        else:
            path = local_dir / (model_name if key == "MODEL" and model_name else name)
            if key == "SHAP" and not path.exists():
                continue
            try:
                with path.open("rb") as stream:
                    content = stream.read(limit + 1)
                if not content or len(content) > limit:
                    raise ValueError()
            except Exception:
                raise ArtifactError(
                    f"{name} missing, unreadable, empty, or oversized; supply an approved artifact release."
                ) from None
        contents[key] = content

    metrics = read_json(contents["METRICS"], "metrics.json")
    shap = read_json(contents["SHAP"], "shap_summary.json") if "SHAP" in contents else None
    try:
        # Suppress raw dependency warnings (which may include artifact content),
        # and reject incompatible serialization versions instead of guessing.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            bundle = pickle.load(io.BytesIO(contents["MODEL"]))
            probe(bundle)
            if bundle["metrics"] != metrics:
                raise ValueError()
            if shap is not None:
                for k in ("schema_sha256", "endpoint_version", "target", "trained_at_utc"):
                    if k in shap and shap[k] != metrics.get(k):
                        raise ValueError()
    except Exception:
        raise ArtifactError(
            "Model validation failed: check bundle, supported features, target, classes [0,1], matching metrics, dependency versions, and predict_proba output."
        ) from None
    return bundle, metrics, shap
