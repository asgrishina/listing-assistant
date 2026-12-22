"""Fine-tune the pretrained network on our categories.

Run: python -m listing_assistant.train_image
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn

from listing_assistant.features import DATASET
from listing_assistant.image_model import Photos, build_model, loader
from listing_assistant.tracking import record

MODEL = Path("models/image_classifier.pt")
LOG = Path("reports/image_training.json")
EPOCHS = 8
BATCH = 48
LR_BACKBONE = 3e-4
LR_HEAD = 2e-3


@torch.inference_mode()
def predict(model: nn.Module, paths: pd.Series) -> np.ndarray:
    model.eval()
    parts = []
    for x, _ in loader(Photos(paths), batch_size=64):
        x = x.cuda(non_blocking=True).to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.float16):
            parts.append(model(x).float().softmax(1).cpu())
    return torch.cat(parts).numpy()


def main() -> None:
    torch.manual_seed(0)
    dataset = pd.read_parquet(DATASET)
    train, val = (dataset[dataset["split"] == s] for s in ["train", "val"])
    categories = sorted(train["category"].unique())
    target = train["category"].map(categories.index)
    batches = loader(Photos(train["path"], target, True), BATCH, shuffle=True, drop_last=True)

    model = build_model(len(categories)).cuda().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.features.parameters(), "lr": LR_BACKBONE},
            {"params": model.classifier.parameters(), "lr": LR_HEAD},
        ],
        weight_decay=0.05,
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, [LR_BACKBONE, LR_HEAD], total_steps=EPOCHS * len(batches), pct_start=0.2
    )
    scaler = torch.amp.GradScaler()
    loss_function = nn.CrossEntropyLoss(label_smoothing=0.1)

    log, best = [], -1.0
    MODEL.parent.mkdir(exist_ok=True)
    for epoch in range(1, EPOCHS + 1):
        start, total = time.time(), 0.0
        model.train()
        for x, y in batches:
            x = x.cuda(non_blocking=True).to(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = loss_function(model(x), y.cuda(non_blocking=True))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            schedule.step()
            total += loss.item()
        predicted = np.array(categories)[predict(model, val["path"]).argmax(1)]
        score = f1_score(val["category"], predicted, average="macro")
        log.append({"epoch": epoch, "train_loss": total / len(batches), "val_macro_f1": score})
        print(json.dumps(log[-1]), f"{time.time() - start:.0f} s", flush=True)
        if score > best:
            best = score
            torch.save({"categories": categories, "weights": model.state_dict()}, MODEL)
    LOG.write_text(json.dumps(log, indent=1))
    settings = {"epochs": EPOCHS, "batch": BATCH, "lr_backbone": LR_BACKBONE, "lr_head": LR_HEAD}
    record("image_classifier", settings | {"train_photos": len(train)}, log)

    model.load_state_dict(torch.load(MODEL)["weights"])
    held_out = dataset[dataset["split"] != "train"]
    np.save("data/probabilities_finetuned.npy", predict(model, held_out["path"]))


if __name__ == "__main__":
    main()
