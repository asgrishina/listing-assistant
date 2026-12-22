"""Train the title model.

Run: python -m listing_assistant.train_text
"""

import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from listing_assistant.text_data import DEVICE, Vocabulary, simulate_typing
from listing_assistant.text_model import TitleModel, encode, score_batches
from listing_assistant.titles import TITLES, UNKNOWN
from listing_assistant.tracking import record

MODEL = Path("models/title_model.pt")
LOG = Path("reports/text_training.json")
EPOCHS = 20
BATCH = 64
LEARNING_RATE = 1e-3
HIDE_CATEGORY = 0.15  # the photo model does not always know the category


def train(table: pd.DataFrame, epochs: int = EPOCHS, verbose: bool = True, **size):
    random.seed(0)
    torch.manual_seed(0)
    parts = {s: table[table["split"] == s] for s in ["train", "val"]}
    vocabulary = Vocabulary.from_titles(parts["train"]["title"])
    categories = sorted(table["category"].unique())
    words, category = encode(parts["train"], vocabulary, categories)
    unknown = categories.index(UNKNOWN)
    model = TitleModel(len(vocabulary), len(categories), **size).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), LEARNING_RATE, weight_decay=0.05)
    steps = epochs * (len(words) // BATCH)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, LEARNING_RATE, total_steps=steps, pct_start=0.1
    )
    check = parts["val"].sample(1500, random_state=0)
    log, best, best_weights = [], -1.0, None
    for epoch in range(1, epochs + 1):
        start, total = time.time(), 0.0
        model.train()
        order = torch.randperm(len(words))
        for i in range(len(words) // BATCH):
            rows = order[i * BATCH : (i + 1) * BATCH]
            y = words[rows]
            y = y[:, : int((y >= 0).sum(1).max())].to(DEVICE)
            c = category[rows].to(DEVICE)
            c = torch.where(torch.rand(len(c), device=DEVICE) < HIDE_CATEGORY, unknown, c)
            scores = model(y[:, :-1].clamp(min=0), c)
            loss = nn.functional.cross_entropy(scores.transpose(1, 2), y, ignore_index=-1)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            total += loss.item()
        batches = score_batches(model, check, vocabulary, categories)
        result = simulate_typing(batches, list(check["title"]), vocabulary)
        log.append(
            {
                "epoch": epoch,
                "train_loss": round(total / (len(words) // BATCH), 3),
                "val_saved": round(float(result.saved()), 4),
                "val_shown_at_once": round(float(np.mean(result.shown_at_once)), 4),
            }
        )
        if verbose:
            print(json.dumps(log[-1]), f"{time.time() - start:.0f} s", flush=True)
        if result.saved() > best:
            best = result.saved()
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_weights)
    return model, vocabulary, categories, log


def main() -> None:
    table = pd.read_parquet(TITLES)
    model, vocabulary, categories, log = train(table)
    contents = {
        "categories": categories,
        "words": vocabulary.words,
        "display": vocabulary.display,
        "weights": model.state_dict(),
    }
    torch.save(contents, MODEL)
    LOG.write_text(json.dumps(log, indent=1))
    settings = {"epochs": EPOCHS, "batch": BATCH, "learning_rate": LEARNING_RATE}
    record("title_autocomplete", settings | {"hide_category": HIDE_CATEGORY}, log)


if __name__ == "__main__":
    main()
