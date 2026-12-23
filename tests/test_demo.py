"""The demo page must give the same answers as the Python assistant.

The test needs a browser: uv run playwright install --only-shell chromium
"""

import os
import shutil
from io import BytesIO
from pathlib import Path

import pytest
import torch
from PIL import Image
from tiny_models import save_tiny_models
from torch import nn

from listing_assistant.assistant import Assistant
from listing_assistant.check_demo import ask_category, ask_words, open_page
from listing_assistant.export_demo import export

COLOURS = [(200, 30, 30), (30, 180, 60), (20, 60, 220), (240, 220, 90)]


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    models, folder = tmp_path_factory.mktemp("models"), tmp_path_factory.mktemp("demo")
    save_tiny_models(models)
    assistant = Assistant(models)
    # This network sees the mean colour of each quarter, so a wrong rotation changes its answer.
    torch.manual_seed(0)
    network = nn.Sequential(nn.AvgPool2d(112), nn.Flatten(), nn.Linear(12, 3))
    assistant.photo_models["B"].network = network
    for name in ["index.html", "style.css", "assistant.js", "page.js"]:
        shutil.copy(Path("demo") / name, folder)
    export(assistant, folder / "models")
    return folder, assistant


@pytest.fixture(scope="module", params=os.environ.get("BROWSERS", "chromium").split())
def page(site, request):
    with open_page(site[0], request.param) as page:
        yield page


def photo(size=(300, 200), mode="RGB", form="PNG", rotation=1) -> bytes:
    """A picture with another colour in each quarter. The rotation is a note, as in phone photos."""
    image = Image.new("RGB", (2, 2))
    image.putdata(COLOURS)
    if mode == "RGBA":
        image.putalpha(Image.frombytes("L", (2, 2), bytes([255, 0, 128, 255])))
    exif = Image.Exif()
    exif[0x0112] = rotation
    buffer = BytesIO()
    image.convert(mode).resize(size, Image.Resampling.NEAREST).save(buffer, form, exif=exif)
    return buffer.getvalue()


PHOTOS = {
    "wide": photo(),
    "tall": photo((90, 400)),
    "small": photo((40, 30)),
    "from a phone": photo((3000, 2000), form="JPEG", rotation=6),
    "transparent": photo(mode="RGBA"),
    "grey": photo(mode="L", form="JPEG"),
}
TEXTS = ["", " ", "R", "Red ", "RED r", "Red, R", "Red ½", "½R", "5R", "Red 5", "Blue’s R", "Red_R"]
TEXTS += ["Красный R", "🙂 R", "Red " * 62, "Red " * 63]


@pytest.mark.parametrize("name", PHOTOS)
def test_same_category_for_a_photo(page, site, name):
    category, candidates = site[1].categories(PHOTOS[name], "B")
    page_category, page_candidates, _ = ask_category(page, PHOTOS[name])
    assert page_category == category
    assert [c for c, _ in page_candidates] == [c for c, _ in candidates]
    expected = [confidence for _, confidence in candidates]
    assert [confidence for _, confidence in page_candidates] == pytest.approx(expected, abs=0.01)


@pytest.mark.parametrize("category", ["rug", "unknown"])
def test_same_words_for_a_text(page, site, category):
    expected = {text: site[1].next_words(text, category) for text in TEXTS}
    assert {text: ask_words(page, text, category) for text in TEXTS} == expected


def test_visitor_uses_the_page(page, site):
    def upload(content: bytes) -> None:
        page.set_input_files("#file", {"name": "a", "mimeType": "image/png", "buffer": content})

    upload(PHOTOS["wide"])
    page.wait_for_selector("#candidates button")
    category, _ = site[1].categories(PHOTOS["wide"], "B")
    assert page.input_value("#category") == (category or "")

    word = site[1].next_words("Red R", category or "unknown")[0]
    page.fill("#title", "Red R")
    page.wait_for_function("word => words.firstChild.textContent === word", arg=word)
    page.press("#title", "Enter")
    assert page.input_value("#title") == f"Red {word} "

    upload(b"not an image")
    page.get_by_text("This file is not a readable image").wait_for()


def test_public_files_have_no_folder_names(site):
    for file in (site[0] / "models").iterdir():
        content = file.read_bytes()
        assert b"site-packages" not in content and str(Path.cwd()).encode() not in content
