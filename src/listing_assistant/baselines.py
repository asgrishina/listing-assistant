"""Two reference models: tiny thumbnails, and features of a pretrained network without fine-tuning.

Run: python -m listing_assistant.baselines
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from listing_assistant.features import DATASET, FEATURES
from listing_assistant.image_model import load_square

STRENGTHS = [100, 30, 10, 3]


def thumbnail(path: str) -> np.ndarray:
    small = load_square(path).resize((12, 12), Image.Resampling.BOX)
    return np.asarray(small, dtype=np.float32).ravel()


def fit_best(name: str, x: np.ndarray, dataset: pd.DataFrame) -> None:
    """Choose the regularisation on validation, then save the probabilities for all held-out rows."""
    rows = {s: (dataset["split"] == s).to_numpy() for s in ["train", "val"]}
    y = dataset["category"].to_numpy()
    best_score, best_model = -1.0, None
    # The small tolerance matters: with the default, rounding differences change the best strength.
    for alpha in STRENGTHS:
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(alpha=alpha, class_weight="balanced", tol=1e-7, max_iter=1000),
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
    with ProcessPoolExecutor(4) as pool:
        thumbnails = np.stack(list(pool.map(thumbnail, dataset["path"], chunksize=64)))
    with threadpool_limits(2):  # more threads wait for each other and need many times longer
        fit_best("thumbnail", thumbnails, dataset)
        fit_best("frozen", np.load(FEATURES), dataset)


if __name__ == "__main__":
    main()
