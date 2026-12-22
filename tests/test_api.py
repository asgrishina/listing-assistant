import json
from io import BytesIO

import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from listing_assistant.api import app
from listing_assistant.assistant import read_image
from listing_assistant.image_model import build_model
from listing_assistant.text_data import Vocabulary
from listing_assistant.text_model import TitleModel


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    """Models with random weights: the tests check the API, not the quality of the answers."""
    folder = tmp_path_factory.mktemp("models")
    categories = ["lamp", "rug", "sofa"]
    weights = build_model(3, pretrained=False).state_dict()
    torch.save({"categories": categories, "weights": weights}, folder / "image_classifier.pt")
    v = Vocabulary.from_titles(pd.Series(["Red Rug", "Red Ring", "Red Lamp", "Blue Rope"] * 3))
    title = {
        "categories": [*categories, "unknown"],
        "words": v.words,
        "display": v.display,
        "weights": TitleModel(len(v), 4).state_dict(),
    }
    torch.save(title, folder / "title_model.pt")
    return folder


def client(folder, monkeypatch, limit: float) -> TestClient:
    (folder / "confidence_limit.json").write_text(json.dumps({"confidence_limit": limit}))
    monkeypatch.setenv("MODEL_DIR", str(folder))
    return TestClient(app)


def picture(mode="RGB", color="red", form="PNG") -> bytes:
    buffer = BytesIO()
    Image.new(mode, (60, 40), color).save(buffer, form)
    return buffer.getvalue()


def test_category_is_filled_in_only_above_the_limit(models, monkeypatch):
    for limit, automatic in [(0.0, True), (1.0, False)]:
        with client(models, monkeypatch, limit) as c:
            answer = c.post("/category", files={"photo": picture()}).json()
        assert len(answer["candidates"]) == 3
        best = answer["candidates"][0]["category"]
        assert answer["category"] == (best if automatic else None)


def test_bad_files_get_a_clear_error(models, monkeypatch):
    with client(models, monkeypatch, 0.5) as c:
        assert c.post("/category", files={"photo": b"not an image"}).status_code == 400
        assert c.post("/category", files={"photo": picture()[:60]}).status_code == 400
        assert c.post("/category", files={"photo": b"0" * 10_000_001}).status_code == 413
        assert c.post("/category").status_code == 422


def test_transparent_background_becomes_white():
    image = read_image(picture("RGBA", (0, 0, 0, 0)))
    assert image.getpixel((5, 5)) == (255, 255, 255)


def test_title_completes_the_typed_letters(models, monkeypatch):
    with client(models, monkeypatch, 0.5) as c:

        def words(text, category="rug"):
            return c.post("/title", json={"text": text, "category": category}).json()["words"]

        assert len(words("")) == 3
        assert len(words("Red ")) == 3
        assert set(words("Red r")) <= {"Red", "Rug", "Ring", "Rope"}
        assert words("Red Ru") == ["Rug"]
        assert words("Red zzz") == []
        assert words("red " * 100) == []
        assert len(words("Zebra ", "unknown")) == 3


def test_title_rejects_wrong_input(models, monkeypatch):
    with client(models, monkeypatch, 0.5) as c:
        assert c.post("/title", json={"text": "Red", "category": "car"}).status_code == 422
        assert c.post("/title", json={"text": "a" * 501}).status_code == 422
