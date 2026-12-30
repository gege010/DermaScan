import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from deployment.api.main import create_app
from src.dermascan.inference import ModelService


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("ANALYSIS_RATE_LIMIT", "100")
    with TestClient(create_app(ModelService(Path("not-a-model-directory")))) as app:
        yield app


def photo(size=(320, 320), dark=False):
    pixels = (
        np.zeros((*size, 3), dtype=np.uint8)
        if dark
        else np.random.default_rng(42).integers(45, 210, (*size, 3), dtype=np.uint8)
    )
    file = io.BytesIO()
    Image.fromarray(pixels).save(file, format="PNG")
    return file.getvalue()


def submit(client, contents=None, **fields):
    return client.post(
        "/api/v1/photo",
        data={"consent": "true", **fields},
        files={"file": ("photo.png", contents or photo(), "image/png")},
    )


class FakeService(ModelService):
    """A loaded service with a fixed answer, so routing is tested without a model file."""

    def __init__(self, answer):
        super().__init__(Path("missing"))
        self.session, self.answer, self.calls = object(), answer, 0
        self.meta = {"domain": "dermoscopy", "classes": ["mel", "nv"]}

    def predict(self, image):
        self.calls += 1
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


MATCH = {
    "candidates": [{"code": "nv", "name": "Nevus", "score": 0.9}],
    "needs_review": True,
    "attention": [[0.0, 1.0]],
}


def test_works_without_a_model_and_never_invents_a_match(client):
    result = submit(client).json()
    assert (result["status"], result["reason"]) == ("checked", "model_off")
    assert result["candidates"] == [] and result["attention"] is None
    assert result["model"]["clinical_validation"] is False


def test_consent_and_file_are_required(client):
    assert submit(client, consent="false").status_code == 422
    assert client.post("/api/v1/photo", data={"consent": "true"}).status_code == 422
    assert submit(client, image_kind="invalid").status_code == 422


def test_image_signature_not_just_mime(client):
    assert submit(client, b"this is not an image").status_code == 422


def test_dark_photo_asks_for_a_retake(client):
    result = submit(client, photo(dark=True)).json()
    assert result["status"] == "retake"
    assert "gelap" in result["quality"]["issues"][0]


def test_blurred_photo_asks_for_a_retake(client):
    ramp = np.linspace(70, 190, 400, dtype=np.uint8)
    file = io.BytesIO()
    Image.fromarray(np.repeat(ramp[None, :, None], 400, 0).repeat(3, 2)).save(file, "PNG")
    assert "buram" in submit(client, file.getvalue()).json()["quality"]["issues"][0]


def test_dermoscopy_photo_returns_the_model_answer():
    with TestClient(create_app(FakeService(MATCH))) as client:
        result = submit(client, image_kind="dermoscopy").json()
    assert result["status"] == "matched"
    assert {key: result[key] for key in MATCH} == MATCH
    assert result["model"]["domain"] == "dermoscopy"


def test_camera_photo_never_reaches_a_dermoscopy_model():
    service = FakeService(MATCH)
    with TestClient(create_app(service)) as client:
        result = submit(client, image_kind="clinical").json()
    assert (result["status"], result["reason"]) == ("checked", "out_of_scope")
    assert result["candidates"] == [] and service.calls == 0


def test_model_errors_do_not_leak():
    with TestClient(create_app(FakeService(RuntimeError("sensitive internal detail")))) as client:
        failed = submit(client, image_kind="dermoscopy")
    assert "sensitive" not in failed.text and failed.json()["reason"] == "model_failed"


def test_health_is_explicit_and_readiness_configurable(client, monkeypatch):
    assert client.get("/health").json()["model"]["available"] is False
    assert client.get("/ready").status_code == 200
    monkeypatch.setenv("REQUIRE_MODEL", "true")
    assert client.get("/ready").status_code == 503
    assert client.get("/health").headers["cache-control"] == "no-store"


def test_file_size_limit(client):
    assert submit(client, b"0" * (10 * 1024 * 1024 + 1)).status_code == 413


def test_rate_limit(monkeypatch):
    monkeypatch.setenv("ANALYSIS_RATE_LIMIT", "1")
    with TestClient(create_app(ModelService(Path("missing")))) as client:
        assert submit(client).status_code == 200
        assert submit(client).status_code == 429
