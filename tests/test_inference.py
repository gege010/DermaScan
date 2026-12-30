import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.dermascan.imaging import PreparedImage, model_input, prepare_image
from src.dermascan.inference import ModelService, activation

META = {
    "schema_version": 2,
    "domain": "dermoscopy",
    "classes": ["bkl", "mel", "nv"],
    "review_classes": ["mel"],
    "review_threshold": 0.2,
    "temperature": 2.0,
}


class FakeSession:
    def __init__(self, logits):
        self.logits, self.pixels = np.array([logits], np.float32), None

    def run(self, names, inputs):
        assert names == ["logits", "maps"]
        self.pixels = inputs["pixels"]
        return self.logits, np.zeros((1, 7, 7, 3), np.float32) + [0.0, 1.0, 2.0]


def service(logits, **patch):
    result = ModelService(Path("missing"))
    result.session, result.meta = FakeSession(logits), META | patch
    return result


def image(size=(320, 320)):
    return PreparedImage(np.full((*size, 3), 160, np.uint8), size[1], size[0], [])


def test_scores_use_the_fitted_temperature():
    model = service([0.0, 0.0, 2 * np.log(8)])
    found = model.predict(image())
    assert [c["code"] for c in found["candidates"]][0] == "nv"
    assert found["candidates"][0]["score"] == pytest.approx(0.8, abs=1e-3)
    assert model.session.pixels.shape == (1, 224, 224, 3)
    assert model.session.pixels.max() == 160, "pixels stay in [0, 255]"


@pytest.mark.parametrize(
    "logits,threshold,expected",
    [
        ([0, 0, 4], 0.1, True),  # runner-up melanoma above the threshold
        ([0, 0, 4], 0.2, False),
        ([0, 4, 0], 0.99, True),  # melanoma first always counts
    ],
)
def test_review_follows_the_threshold_from_validation(logits, threshold, expected):
    found = service(logits, review_threshold=threshold).predict(image())
    assert found["needs_review"] is expected


def test_attention_shows_the_first_label_and_survives_an_empty_map():
    assert np.asarray(service([0, 0, 4]).predict(image())["attention"]).max() == 1
    assert activation(np.full((7, 7), -1.0)) is None


@pytest.mark.parametrize("logits", [[np.nan, 0, 0], [0, 0]])
def test_bad_model_output_is_rejected(logits):
    with pytest.raises(ValueError, match="Invalid model output"):
        service(logits).predict(image())


@pytest.mark.parametrize(
    "enabled,patch", [(False, {}), (True, {"schema_version": 1}), (True, {"classes": ["acne"]})]
)
def test_unusable_or_disabled_model_stays_off(tmp_path, enabled, patch):
    (tmp_path / "dermoscopy.onnx").write_bytes(b"not a model")
    (tmp_path / "dermoscopy.json").write_text(json.dumps(META | patch))
    model = ModelService(tmp_path, enabled)
    model.load()
    assert model.available is False
    assert model.describe()["class_count"] == 0


def test_serving_and_training_shrink_a_photo_the_same_way():
    """Fine detail must average out. Skipping pixels would turn stripes into a flat colour."""
    stripes = np.zeros((900, 1200, 3), np.uint8)
    stripes[:, ::2] = 200
    file = io.BytesIO()
    Image.fromarray(stripes).save(file, "PNG")
    served = prepare_image(file.getvalue()).tensor()[0]
    trained = model_input(Image.fromarray(stripes))
    assert abs(served - trained).max() <= 3
    assert served.mean() == pytest.approx(100, abs=3)
