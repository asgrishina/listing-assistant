"""Models with random weights. They check the API and the container, not the quality of the answers.

Run: python tests/tiny_models.py models
"""

import json
import sys
from pathlib import Path

import pandas as pd
import torch

from listing_assistant.image_model import build_model
from listing_assistant.text_data import Vocabulary
from listing_assistant.text_model import TitleModel


def save_tiny_models(folder: Path) -> None:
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
    (folder / "confidence_limit.json").write_text(json.dumps({"confidence_limit": 0.5}))


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir()  # stops if the folder exists, so that it never replaces trained models
    save_tiny_models(folder)
