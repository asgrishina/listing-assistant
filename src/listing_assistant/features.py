"""Describe each photo with a pretrained network, then remove train photos that repeat the held-out
photos. Sellers list one product many times (other colour, other phone model), and such twins would
make the test too easy.

Run: python -m listing_assistant.features
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from listing_assistant.data import TABLE
from listing_assistant.image_model import Photos, build_model, loader

DATASET = Path("data/dataset.parquet")
FEATURES = Path("data/features.npy")  # one row for each row of the dataset
TWIN_SIMILARITY = 0.95  # checked by eye: pairs above this value show the same product


@torch.inference_mode()
def extract(paths: pd.Series) -> np.ndarray:
    model = build_model(1)
    model.classifier = nn.Identity()
    model = model.cuda().eval().to(memory_format=torch.channels_last)
    parts = []
    for x, _ in loader(Photos(paths), batch_size=64):
        x = x.cuda(non_blocking=True).to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.float16):
            parts.append(model(x).float().cpu())
    return torch.cat(parts).numpy()


def find_twins(features: np.ndarray, split: pd.Series) -> np.ndarray:
    """Mark train rows that are almost identical to a validation or test row."""
    unit = features / np.linalg.norm(features, axis=1, keepdims=True)
    train, held_out = (split == "train").to_numpy(), split.isin(["val", "test"]).to_numpy()
    twins = np.zeros(len(split), dtype=bool)
    twins[train] = (unit[train] @ unit[held_out].T).max(axis=1) > TWIN_SIMILARITY
    return twins


def main() -> None:
    table = pd.read_parquet(TABLE)
    features = extract(table["path"])
    twins = find_twins(features, table["split"])
    dataset = table[~twins].reset_index(drop=True)
    print(f"Removed {twins.sum()} of {(table['split'] == 'train').sum()} train photos as twins")
    print(dataset.groupby(["category", "split"]).size().unstack(fill_value=0).to_string())
    np.save(FEATURES, features[~twins])
    dataset.to_parquet(DATASET)


if __name__ == "__main__":
    main()
