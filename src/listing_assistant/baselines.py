"""Two reference models: tiny thumbnails, and features of a pretrained network without fine-tuning.

Run: python -m listing_assistant.baselines
"""

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from listing_assistant.features import DATASET, FEATURES
from listing_assistant.image_model import load_square

STRENGTHS = [100, 10, 1, 0.1]


def thumbnail(path: str) -> np.ndarray:
    small = load_square(path).resize((12, 12), Image.Resampling.BOX)
    return np.asarray(small, dtype=np.float32).ravel()


def fit_best(name: str, x: np.ndarray, dataset: pd.DataFrame) -> None:
    """Choose the regularisation on validation, then save the probabilities for all held-out rows."""
    rows = {s: (dataset["split"] == s).to_numpy() for s in ["train", "val"]}
    y = dataset["category"].to_numpy()
    best_score, best_model = -1.0, None
    for alpha in STRENGTHS:
        model = make_pipeline(
            StandardScaler(), LogisticRegression(alpha=alpha, class_weight="balanced", max_iter=300)
        )
        model.fit(x[rows["train"]], y[rows["train"]])
        score = f1_score(y[rows["val"]], model.predict(x[rows["val"]]), average="macro")
        print(f"{name:<10} alpha={alpha:<5} validation macro-F1 {score:.3f}")
        if score > best_score:
            best_score, best_model = score, model
    held_out = ~rows["train"]
    np.save(f"data/probabilities_{name}.npy", best_model.predict_proba(x[held_out]))


def main() -> None:
    dataset = pd.read_parquet(DATASET)
    fit_best("thumbnail", np.stack([thumbnail(p) for p in dataset["path"]]), dataset)
    fit_best("frozen", np.load(FEATURES), dataset)


if __name__ == "__main__":
    main()
