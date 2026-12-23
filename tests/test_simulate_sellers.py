import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from tiny_models import save_tiny_models

from listing_assistant.api import app
from listing_assistant.simulate_sellers import Seller


@pytest.fixture
def shop(tmp_path, monkeypatch):
    """API with tiny models, and one product. With this limit, each photo gets a category."""
    save_tiny_models(tmp_path)
    limits = {"image_classifier": 0.0, "image_baseline": 0.0}
    (tmp_path / "confidence_limits.json").write_text(json.dumps(limits))
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("EVENT_LOG", str(tmp_path / "events.jsonl"))
    Image.new("RGB", (60, 40), "red").save(tmp_path / "photo.jpg")
    product = {"image_id": "p1", "path": tmp_path / "photo.jpg", "title": "Red Rug", "category": ""}
    with TestClient(app) as client:
        yield client, pd.Series(product), tmp_path / "events.jsonl"


def last_event(log) -> dict:
    return json.loads(log.read_text().splitlines()[-1])


def test_only_a_careful_seller_corrects_a_wrong_category(shop):
    client, product, log = shop
    seller = Seller(0, client)
    seller.care, seller.uses_title_help = 1.0, False
    seller.publish(product)
    careful = last_event(log)
    assert careful["category"] == "" != careful["suggested"]
    seller.care = 0.0
    seller.publish(product)
    careless = last_event(log)
    assert careless["category"] == careless["suggested"] != ""


def test_suggestions_save_key_presses_only_if_the_seller_looks(shop):
    seller = Seller(0, shop[0])
    seller.attention = 0.0
    assert seller.type_title("Red Rug", "unknown") == (7, 7)
    seller.attention = 1.0
    letters, key_presses = seller.type_title("Red Rug", "unknown")
    assert letters == 7 and key_presses < 7


def test_a_seller_always_has_the_same_products():
    known = pd.DataFrame({"image_id": np.arange(1000), "category": "rug"})
    unknown = pd.DataFrame({"image_id": np.arange(1000, 2000), "category": "unknown"})
    first, second = (
        [p["image_id"] for p in Seller(3, None).products(known, unknown, 0.5)] for _ in range(2)
    )
    assert first == second and 2 <= len(first) <= 8
