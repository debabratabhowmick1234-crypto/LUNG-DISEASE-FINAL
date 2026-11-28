from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

SAMPLE = Path(__file__).parent / "demo_assets" / "public-chest-xray.jpg"
LABELS = ("NORMAL", "PNEUMONIA", "TUBERCULOSIS")


def test_checkpoint_predicts_and_grad_cam_keeps_the_same_scores(monkeypatch, tmp_path):
    from inference import ChestXRayClassifier, read_image

    monkeypatch.chdir(tmp_path)
    classifier = ChestXRayClassifier()
    image = read_image(SAMPLE.read_bytes())
    result, _ = classifier.predict(image)
    explained, heatmap = classifier.predict(image, include_heatmap=True)

    assert tuple(result.scores) == LABELS
    assert sum(result.scores.values()) == pytest.approx(1)
    assert result.label == max(result.scores, key=result.scores.get)
    assert explained.scores == pytest.approx(result.scores)
    assert heatmap.mode == "RGB"
    assert heatmap.size == (224, 224)
    assert heatmap.getextrema()[0] != heatmap.getextrema()[1]


def test_decoder_checks_actual_format_and_pixel_count(monkeypatch):
    import inference

    gif = BytesIO()
    Image.new("RGB", (4, 4)).save(gif, format="GIF")
    with pytest.raises(inference.InvalidImage):
        inference.read_image(gif.getvalue())

    monkeypatch.setattr(inference, "MAX_IMAGE_PIXELS", 100)
    with pytest.raises(inference.ImageTooLarge):
        inference.read_image(SAMPLE.read_bytes())


def test_api_health_prediction_and_input_errors():
    from fastapi.testclient import TestClient

    from api import app
    from inference import MAX_IMAGE_BYTES

    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ready"}
        response = client.post(
            "/predict", content=SAMPLE.read_bytes(), headers={"Content-Type": "image/jpeg"}
        )
        assert response.status_code == 200
        result = response.json()
        assert set(result["scores"]) == set(LABELS)
        assert result["label"] == max(result["scores"], key=result["scores"].get)
        assert sum(result["scores"].values()) == pytest.approx(1)

        assert client.post("/predict", content=b"hello").status_code == 415
        headers = {"Content-Type": "image/png"}
        assert client.post("/predict", content=b"broken", headers=headers).status_code == 422
        # A generator exercises the size cap for chunked bodies without Content-Length.
        chunks = iter((b"0" * MAX_IMAGE_BYTES, b"1"))
        assert client.post("/predict", content=chunks, headers=headers).status_code == 413


def test_streamlit_public_sample_and_grad_cam(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv("LUNG_DEMO_ALLOW_UPLOADS", raising=False)
    app = AppTest.from_file(str(Path(__file__).parent / "app.py")).run(timeout=45)
    assert not app.exception
    assert not app.error
    assert not app.get("file_uploader")
    assert len(app.metric) == 3
    assert len(app.get("image")) == 1
    app.checkbox[0].check().run(timeout=45)
    assert not app.exception
    assert not app.error
    assert len(app.get("image")) == 2
