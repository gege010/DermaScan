import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from deployment.api.main import create_app
from src.dermascan.imaging import prepare_image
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
    """A loaded service with fixed scores, so routing is tested without TensorFlow."""

    def __init__(self, candidates, attention=None):
        super().__init__(Path("missing"))
        self.model, self.kind, self.candidates, self.grid = object(), "test", candidates, attention

    def predict(self, *args):
        if isinstance(self.candidates, Exception):
            raise self.candidates
        return self.candidates

    def attention(self, *args):
        if isinstance(self.grid, Exception):
            raise self.grid
        return self.grid


def result_with(candidates, attention=None):
    with TestClient(create_app(FakeService(candidates, attention))) as client:
        response = submit(client)
    assert response.status_code == 200
    return response


def candidate(code, score):
    return {"code": code, "name": code, "score": score}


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


def test_image_range_contract():
    array = prepare_image(photo()).tensor((300, 300))
    assert array.shape == (1, 300, 300, 3)
    assert array.dtype == np.float32
    assert array.max() > 1


def test_match_returns_candidates_and_attention():
    result = result_with([candidate("acne", 0.9)], [[0.0, 1.0]]).json()
    assert result["status"] == "matched"
    assert result["attention"] == [[0.0, 1.0]]
    assert result["needs_review"] is False


@pytest.mark.parametrize(
    "candidates,expected",
    [
        ([candidate("mel", 0.99)], True),
        ([candidate("nv", 0.8), candidate("mel", 0.12)], True),
        ([candidate("nv", 0.97), candidate("mel", 0.02)], False),
    ],
)
def test_review_labels_raise_the_recommendation_even_as_runner_up(candidates, expected):
    assert result_with(candidates).json()["needs_review"] is expected


def test_no_candidates_means_out_of_scope():
    assert result_with([]).json()["reason"] == "out_of_scope"


def test_model_and_attention_errors_do_not_leak():
    failed = result_with(RuntimeError("sensitive internal detail"))
    assert "sensitive" not in failed.text and failed.json()["reason"] == "model_failed"
    partial = result_with([candidate("acne", 0.9)], RuntimeError("sensitive")).json()
    assert partial["status"] == "matched" and partial["attention"] is None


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


def test_guides_are_served(client):
    assert len(client.get("/api/v1/knowledge").json()) >= 12
