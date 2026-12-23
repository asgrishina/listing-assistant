"""Compare the models on the test photos, choose the confidence limit and draw the figures.

Run: python -m listing_assistant.evaluate_image
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score

from listing_assistant.categories import OUT_OF_SCOPE
from listing_assistant.features import DATASET
from listing_assistant.image_model import load_square

MODELS = ["thumbnail", "frozen", "finetuned"]
# The system fills in a category alone only above a confidence limit. The limit must give this
# accuracy on validation photos, and it must reject this share of products of unknown types.
TARGET_ACCURACY = 0.97
TARGET_REJECTED = 0.90
FIGURES = Path("reports/figures")
METRICS = Path("reports/image_metrics.json")
LIMITS = Path("models/confidence_limits.json")  # the API reads the limits from here
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"

plt.rcParams |= {
    "figure.dpi": 150, "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#d0d0d0",
    "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight",
}  # fmt: skip


def confidence_limit(confidence: np.ndarray, correct: np.ndarray, target: float) -> float:
    """Return the lowest limit at which the accepted answers reach the target accuracy."""
    order = np.argsort(-confidence)
    accuracy = np.cumsum(correct[order]) / np.arange(1, len(order) + 1)
    reached = np.flatnonzero(accuracy >= target)
    return float(confidence[order][reached[-1]]) if len(reached) else 1.0


def bootstrap(y: np.ndarray, predictions: dict[str, np.ndarray], rounds: int = 500) -> dict:
    """95 % intervals of macro-F1. All models see the same resampled photos."""
    rng = np.random.default_rng(0)
    scores = {name: [] for name in predictions}
    for _ in range(rounds):
        rows = rng.integers(0, len(y), len(y))
        for name, predicted in predictions.items():
            scores[name].append(f1_score(y[rows], predicted[rows], average="macro"))
    gain = np.subtract(scores["finetuned"], scores["frozen"])
    return {
        name: np.percentile(values, [2.5, 97.5]).round(3).tolist()
        for name, values in {**scores, "finetuned_minus_frozen": gain}.items()
    }


def draw_photos(rows: pd.DataFrame, captions: list[str], columns: int, path: Path) -> None:
    n_rows = -(-len(rows) // columns)
    figure, axes = plt.subplots(n_rows, columns, figsize=(columns * 1.35, n_rows * 1.6))
    for axis in axes.flat:
        axis.axis("off")
    for axis, photo, caption in zip(axes.flat, rows["path"], captions):
        axis.imshow(load_square(photo))
        axis.set_title(caption, fontsize=6.5)
    figure.savefig(path)
    plt.close(figure)


def draw_f1_by_category(f1: pd.DataFrame, path: Path) -> None:
    f1 = f1.sort_values("finetuned")
    figure, axis = plt.subplots(figsize=(6.2, 7))
    axis.hlines(f1.index, f1["frozen"], f1["finetuned"], color="#d0d0d0", lw=2, zorder=1)
    axis.scatter(f1["frozen"], f1.index, s=36, color=ORANGE, label="Frozen features")
    axis.scatter(f1["finetuned"], f1.index, s=36, color=BLUE, label="Fine-tuned network")
    axis.set_yticks(range(len(f1)), [f"{name} ({n})" for name, n in zip(f1.index, f1["n"])])
    axis.set_xlabel("F1 on test photos (number of test photos in brackets)")
    axis.grid(axis="x", color="#ececec")
    axis.set_axisbelow(True)
    axis.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2)
    figure.savefig(path)
    plt.close(figure)


def draw_coverage(confidence: np.ndarray, correct: np.ndarray, chosen: dict, path: Path) -> None:
    order = np.argsort(-confidence)
    count = np.arange(1, len(order) + 1)
    share, accuracy = count / len(order), np.cumsum(correct[order]) / count
    figure, axis = plt.subplots(figsize=(6.2, 3.4))
    axis.plot(share[50:], accuracy[50:], color=BLUE, lw=2)
    axis.scatter(chosen["coverage"], chosen["accuracy"], s=60, color=ORANGE, zorder=3)
    axis.annotate(
        f"Chosen limit: {chosen['coverage']:.0%} automatic,\n{chosen['accuracy']:.1%} correct",
        (chosen["coverage"], chosen["accuracy"]), xytext=(-12, -34),
        textcoords="offset points", ha="right",
    )  # fmt: skip
    axis.set_xlabel("Share of photos that get an automatic category")
    axis.set_ylabel("Accuracy of these categories")
    axis.xaxis.set_major_formatter("{x:.0%}")
    axis.yaxis.set_major_formatter("{x:.1%}")
    axis.grid(color="#ececec")
    figure.savefig(path)
    plt.close(figure)


def main() -> None:
    dataset = pd.read_parquet(DATASET)
    held_out = dataset[dataset["split"] != "train"].reset_index(drop=True)
    categories = np.array(sorted(dataset.loc[dataset["split"] == "train", "category"].unique()))
    probabilities = {name: np.load(f"data/probabilities_{name}.npy") for name in MODELS}
    is_val, is_test, is_other = (held_out["split"] == s for s in ["val", "test", "out_of_scope"])
    y = held_out["category"].to_numpy()
    predicted = {name: categories[p.argmax(1)] for name, p in probabilities.items()}
    on_test = {name: p[is_test] for name, p in predicted.items()}

    intervals = bootstrap(y[is_test], on_test)
    metrics = {
        "test_photos": int(is_test.sum()),
        "models": {
            name: {
                "val_macro_f1": round(f1_score(y[is_val], p[is_val], average="macro"), 3),
                "test_macro_f1": round(f1_score(y[is_test], p[is_test], average="macro"), 3),
                "test_macro_f1_95": intervals[name],
                "test_accuracy": round(accuracy_score(y[is_test], p[is_test]), 3),
                "test_top3_accuracy": round(
                    top_k_accuracy_score(
                        y[is_test], probabilities[name][is_test], k=3, labels=categories
                    ),
                    3,
                ),
            }
            for name, p in predicted.items()
        },
        "finetuned_minus_frozen_95": intervals["finetuned_minus_frozen"],
    }

    # Five unknown product types help to choose the limit. The other five only test it.
    known_unknown = is_other & held_out["label"].isin(OUT_OF_SCOPE[:5])
    new_unknown = is_other & ~known_unknown

    def choose_limits(confidence: np.ndarray, correct: np.ndarray) -> tuple[float, float]:
        """Return the limit for the accuracy only, and the limit for both rules."""
        accuracy_only = confidence_limit(confidence[is_val], correct[is_val], TARGET_ACCURACY)
        unknown = float(np.quantile(confidence[known_unknown], TARGET_REJECTED))
        return accuracy_only, max(accuracy_only, unknown)

    def describe(confidence: np.ndarray, correct: np.ndarray, limit: float) -> dict:
        accepted = confidence >= limit
        return {
            "confidence_limit": round(limit, 3),
            "coverage": round(accepted[is_test].mean(), 3),
            "accuracy": round(correct[is_test & accepted].mean(), 3),
            "unknown_products_rejected": round(1 - accepted[new_unknown].mean(), 3),
            "unknown_products": int(new_unknown.sum()),
        }

    simple = probabilities["frozen"].max(1), predicted["frozen"] == y
    confidence, correct = probabilities["finetuned"].max(1), predicted["finetuned"] == y
    accuracy_only, chosen = choose_limits(confidence, correct)
    simple_limit = choose_limits(*simple)[1]
    metrics["limit_accuracy_only"] = describe(confidence, correct, accuracy_only)
    metrics["limit_chosen"] = describe(confidence, correct, chosen)
    metrics["limit_frozen"] = describe(*simple, simple_limit)
    LIMITS.write_text(json.dumps({"image_baseline": simple_limit, "image_classifier": chosen}))

    errors = pd.DataFrame({"true": y, "predicted": predicted["finetuned"]})[is_test & ~correct]
    pairs = errors.value_counts().head(8)
    metrics["top_confusions"] = [[*pair, int(n)] for pair, n in pairs.items()]
    METRICS.write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics, indent=1))

    FIGURES.mkdir(parents=True, exist_ok=True)
    f1 = pd.DataFrame(
        {
            name: f1_score(y[is_test], on_test[name], average=None, labels=categories)
            for name in ["frozen", "finetuned"]
        },
        index=categories,
    )
    f1["n"] = pd.Series(y[is_test]).value_counts()
    draw_f1_by_category(f1, FIGURES / "image_f1_by_category.png")
    draw_coverage(
        confidence[is_test],
        correct[is_test],
        metrics["limit_chosen"],
        FIGURES / "image_coverage.png",
    )
    train = dataset[dataset["split"] == "train"]
    examples = train.sort_values("category").groupby("category").sample(1, random_state=4)
    draw_photos(examples, list(examples["category"]), 10, FIGURES / "image_categories.png")
    worst = held_out.assign(p=confidence, guess=predicted["finetuned"])[is_test & ~correct]
    worst = worst.sort_values("p", ascending=False).head(16)
    captions = [f"{r.category}\n→ {r.guess}" for r in worst.itertuples()]
    draw_photos(worst, captions, 8, FIGURES / "image_errors.png")


if __name__ == "__main__":
    main()
