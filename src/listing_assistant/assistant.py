"""Load both trained models and answer the two questions of the marketplace website."""

import json
from io import BytesIO
from pathlib import Path

import torch
from PIL import Image, ImageOps

from listing_assistant.image_model import build_model, square, to_tensor
from listing_assistant.text_data import MAX_WORDS, SHOWN, WORD, Vocabulary, split_words
from listing_assistant.text_model import TitleModel

MAX_PIXELS = 50_000_000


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


class Assistant:
    def __init__(self, folder: Path):
        photo = torch.load(folder / "image_classifier.pt", map_location="cpu")
        self.photo_categories = photo["categories"]
        self.photo_model = build_model(len(self.photo_categories), pretrained=False).eval()
        self.photo_model.load_state_dict(photo["weights"])
        self.limit = json.loads((folder / "confidence_limit.json").read_text())["confidence_limit"]

        title = torch.load(folder / "title_model.pt", map_location="cpu")
        self.title_categories = title["categories"]
        self.vocabulary = Vocabulary(title["words"], title["display"])
        self.title_model = TitleModel(len(self.vocabulary), len(self.title_categories)).eval()
        self.title_model.load_state_dict(title["weights"])

    @torch.inference_mode()
    def categories(self, data: bytes) -> list[tuple[str, float]]:
        """Return the best three categories with their confidence."""
        x = to_tensor(square(read_image(data)))[None]
        best = self.photo_model(x).softmax(1)[0].topk(3)
        return [(self.photo_categories[i], p) for p, i in zip(best.values.tolist(), best.indices)]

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
