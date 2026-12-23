import json
from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from tiny_models import save_tiny_models

from listing_assistant.api import app, version_for
from listing_assistant.assistant import read_image


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    folder = tmp_path_factory.mktemp("models")
    save_tiny_models(folder)
    return folder


def client(folder, monkeypatch, limit: float) -> TestClient:
    limits = {"image_classifier": limit, "image_baseline": limit}
    (folder / "confidence_limits.json").write_text(json.dumps(limits))
    monkeypatch.setenv("MODEL_DIR", str(folder))
    monkeypatch.setenv("EVENT_LOG", str(folder / "events.jsonl"))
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


def test_half_of_the_sellers_get_version_b_and_keep_it():
    versions = [version_for(f"seller-{i}", 0.5) for i in range(10_000)]
    assert 4_800 < versions.count("B") < 5_200
    assert versions == [version_for(f"seller-{i}", 0.5) for i in range(10_000)]
    assert version_for("seller-1", 1.0) == "B" and version_for("seller-1", 0.0) == "A"


def test_published_products_are_recorded_with_the_version(models, monkeypatch):
    monkeypatch.setenv("SHARE_B", "0.5")
    sellers = {version_for(f"s{i}", 0.5): f"s{i}" for i in range(20)}
    assert set(sellers) == {"A", "B"}
    with client(models, monkeypatch, 0.0) as c:
        for version, seller in sellers.items():
            answer = c.post("/category", files={"photo": picture()}, data={"seller": seller}).json()
            event = {
                "seller": seller,
                "product": "p1",
                "suggested": answer["category"],
                "category": "unknown",
                "waited_ms": 12.5,
                "letters": 30,
                "key_presses": 12,
            }
            assert c.post("/listing", json=event).status_code == 204
            last = json.loads((models / "events.jsonl").read_text().splitlines()[-1])
            assert last["version"] == version and last["key_presses"] == 12
        page = c.get("/metrics").text
    assert 'listings_total{version="A",work="manual"}' in page
    assert 'answer_seconds_count{path="/category",status="200"}' in page


def test_random_addresses_do_not_create_new_series(models, monkeypatch):
    with client(models, monkeypatch, 0.5) as c:
        assert c.get("/random-address-123").status_code == 404
        page = c.get("/metrics").text
    assert "random-address" not in page and 'path="other",status="404"' in page
