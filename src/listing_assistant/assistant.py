"""Load the trained models and answer the two questions of the marketplace website."""

import json
from collections.abc import Iterable
from io import BytesIO
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import nn

from listing_assistant.image_model import build_model, square, to_tensor
from listing_assistant.text_data import MAX_WORDS, SHOWN, WORD, Vocabulary, split_words
from listing_assistant.text_model import TitleModel

MAX_PIXELS = 50_000_000
IMAGE_MODELS = {"A": "image_baseline", "B": "image_classifier"}  # versions of the A/B test


class BadImage(ValueError):
    pass


def read_image(data: bytes) -> Image.Image:
    try:
        image = Image.open(BytesIO(data))
        if image.width * image.height > MAX_PIXELS:
            raise BadImage("The image has too many pixels")
        image = ImageOps.exif_transpose(image)  # phones save the rotation separately
        if image.has_transparency_data:  # without this step, transparent areas become black
            image = image.convert("RGBA")
            white = Image.new("RGBA", image.size, "white")
            image = Image.alpha_composite(white, image)
        return image.convert("RGB")
    except (OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise BadImage("The file is not a readable image") from error


class PhotoModel:
    """One version of the image model, with the confidence limit that belongs to it."""

    def __init__(self, folder: Path, name: str):
        self.limit = json.loads((folder / "confidence_limits.json").read_text())[name]
        saved = torch.load(folder / f"{name}.pt", map_location="cpu")
        self.categories = saved["categories"]
        self.network = build_model(len(self.categories), pretrained=False)
        if "classifier.weight" in saved["weights"]:  # the simple model has only one linear layer
            features = self.network.classifier[0].in_features
            self.network.classifier = nn.Linear(features, len(self.categories))
        self.network.load_state_dict(saved["weights"])
        self.network.eval()


class Assistant:
    def __init__(self, folder: Path, versions: Iterable[str] = "B"):
        self.photo_models = {v: PhotoModel(folder, IMAGE_MODELS[v]) for v in versions}

        title = torch.load(folder / "title_model.pt", map_location="cpu")
        self.title_categories = title["categories"]
        self.vocabulary = Vocabulary(title["words"], title["display"])
        self.title_model = TitleModel(len(self.vocabulary), len(self.title_categories)).eval()
        self.title_model.load_state_dict(title["weights"])

    @torch.inference_mode()
    def categories(self, data: bytes, version: str) -> tuple[str | None, list[tuple[str, float]]]:
        """Return the category, if the model is sure, and the best three with their confidence."""
        model = self.photo_models[version]
        x = to_tensor(square(read_image(data)))[None]
        best = model.network(x).softmax(1)[0].topk(3)
        candidates = [(model.categories[i], p) for p, i in zip(best.values.tolist(), best.indices)]
        name, confidence = candidates[0]
        return name if confidence >= model.limit else None, candidates

    @torch.inference_mode()
    def next_words(self, text: str, category: str) -> list[str]:
        """Complete the last word of the text, or suggest a new word after a space."""
        typed = ""
        last = next(reversed(list(WORD.finditer(text))), None)
        if last and last.end() == len(text) and last.group()[0].isalnum():
            typed, text = last.group().lower().replace("’", "'"), text[: last.start()]
        if len(split_words(text)) >= MAX_WORDS - 1:
            return []
        words = torch.tensor([self.vocabulary.encode(text)[:-1]], dtype=torch.long)
        number = torch.tensor([self.title_categories.index(category)])
        scores = self.title_model(words, number)[0, -1]
        possible = [i for i, w in enumerate(self.vocabulary.words) if i > 1 and w.startswith(typed)]
        best = scores[possible].topk(min(SHOWN, len(possible))).indices
        return [self.vocabulary.display[self.vocabulary.words[possible[i]]] for i in best]
