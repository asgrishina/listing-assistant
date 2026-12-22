"""Compare the autocomplete models on the test titles and draw the figure.

Run: python -m listing_assistant.evaluate_text
"""

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import CountVectorizer

from listing_assistant.evaluate_image import BLUE, FIGURES, ORANGE
from listing_assistant.ngram import NGram
from listing_assistant.text_data import DEVICE, WORD, Typing, Vocabulary, simulate_typing
from listing_assistant.text_model import TitleModel, score_batches
from listing_assistant.titles import TITLES, UNKNOWN
from listing_assistant.train_text import MODEL

METRICS = Path("reports/text_metrics.json")
NGRAM = {"order": 6, "strength": 0.3}  # best values on validation titles
NGRAM_WEIGHT = 0.3  # in the mix with the Transformer, also chosen on validation titles
FAMILIAR = 0.5  # share of common words with the most similar train title


def probabilities(model, table, vocabulary, categories):
    for scores in score_batches(model, table, vocabulary, categories):
        yield scores.softmax(1)


def mixed(ngram: NGram, net, table: pd.DataFrame, weight: float = NGRAM_WEIGHT):
    """Average the probabilities of both models, for a few titles at a time to limit the memory."""
    for start in range(0, len(table), 64):
        rows = table.iloc[start : start + 64]
        a, b = (torch.cat([x.cpu() for x in f(rows)]) for f in (ngram.score_batches, net))
        yield weight * a + (1 - weight) * b


def similarity_to_train(train: pd.Series, test: pd.Series) -> np.ndarray:
    """Jaccard similarity of the word sets of each test title and its closest train title."""
    counter = CountVectorizer(token_pattern=WORD.pattern, binary=True, dtype=np.float32)
    a = counter.fit_transform(pd.concat([train, test]))
    a_train, a_test = a[: len(train)], a[len(train) :]
    size_train, size_test = np.asarray(a_train.sum(1)).ravel(), np.asarray(a_test.sum(1)).ravel()
    best = []
    for start in range(0, len(test), 500):
        common = (a_test[start : start + 500] @ a_train.T).toarray()
        total = size_test[start : start + 500, None] + size_train[None] - common
        best.append((common / total).max(1))
    return np.concatenate(best)


def saved(result: Typing, rows: np.ndarray | None = None) -> float:
    presses, letters = result.saved_per_title()
    rows = np.arange(len(presses)) if rows is None else rows
    return float(1 - presses[rows].sum() / letters[rows].sum())


def interval(results: list[Typing], rounds: int = 1000) -> list[float]:
    """95 % interval of the saved share, or of the difference of two models on the same titles."""
    rng = np.random.default_rng(0)
    n = len(results[0].saved_per_title()[0])
    draws = [rng.integers(0, n, n) for _ in range(rounds)]
    scores = [np.array([saved(r, rows) for rows in draws]) for r in results]
    values = scores[0] if len(scores) == 1 else scores[0] - scores[1]
    return np.percentile(values, [2.5, 97.5]).round(4).tolist()


def draw_by_category(frame: pd.DataFrame, path: Path) -> None:
    frame = frame.sort_values("transformer")
    figure, axis = plt.subplots(figsize=(6.2, 7))
    axis.hlines(frame.index, frame["ngram"], frame["transformer"], color="#d0d0d0", lw=2, zorder=1)
    axis.scatter(frame["ngram"], frame.index, s=36, color=ORANGE, label="N-gram model")
    axis.scatter(frame["transformer"], frame.index, s=36, color=BLUE, label="Transformer")
    axis.set_yticks(range(len(frame)), [f"{c} ({n})" for c, n in zip(frame.index, frame["n"])])
    axis.set_xlabel("Key presses saved on test titles (number of titles in brackets)")
    axis.xaxis.set_major_formatter("{x:.0%}")
    axis.grid(axis="x", color="#ececec")
    axis.set_axisbelow(True)
    axis.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2)
    figure.savefig(path)
    plt.close(figure)


def milliseconds_on_cpu(model: TitleModel) -> float:
    model = model.cpu().eval()
    words, category = torch.randint(2, 1000, (1, 15)), torch.tensor([0])
    with torch.inference_mode():
        for _ in range(20):
            model(words, category)
        start = time.perf_counter()
        for _ in range(100):
            model(words, category)
    return (time.perf_counter() - start) * 10


def main() -> None:
    table = pd.read_parquet(TITLES)
    train, test = (table[table["split"] == s].reset_index(drop=True) for s in ["train", "test"])
    saved_model = torch.load(MODEL)
    vocabulary = Vocabulary(saved_model["words"], saved_model["display"])
    categories = saved_model["categories"]
    model = TitleModel(len(vocabulary), len(categories)).to(DEVICE)
    model.load_state_dict(saved_model["weights"])
    ngram = NGram(train, vocabulary, **NGRAM)
    popular = NGram(train.assign(category=UNKNOWN), vocabulary, order=1, strength=1)
    hidden = test.assign(category=UNKNOWN)

    def net(rows: pd.DataFrame):
        return probabilities(model, rows, vocabulary, categories)

    batches = {
        "popular_words": popular.score_batches(hidden),
        "ngram_without_category": ngram.score_batches(hidden),
        "ngram": ngram.score_batches(test),
        "transformer_without_category": net(hidden),
        "transformer": net(test),
        "mixed": mixed(ngram, net, test),
    }
    titles = list(test["title"])
    results = {name: simulate_typing(b, titles, vocabulary) for name, b in batches.items()}

    similarity = similarity_to_train(train["title"], test["title"])
    familiar = similarity >= FAMILIAR
    metrics = {
        "test_titles": len(test),
        "vocabulary": len(vocabulary),
        "familiar_titles": round(float(familiar.mean()), 3),
        "models": {
            name: {
                "saved": round(saved(r), 4),
                "saved_95": interval([r]),
                "shown_before_first_letter": round(float(r.shown_at_once.mean()), 4),
                "saved_familiar": round(saved(r, np.flatnonzero(familiar)), 4),
                "saved_new": round(saved(r, np.flatnonzero(~familiar)), 4),
            }
            for name, r in results.items()
        },
        "difference_95": {
            "transformer_minus_ngram": interval([results["transformer"], results["ngram"]]),
            "category_for_transformer": interval(
                [results["transformer"], results["transformer_without_category"]]
            ),
            "mixed_minus_transformer": interval([results["mixed"], results["transformer"]]),
        },
        "transformer_ms_on_cpu": round(milliseconds_on_cpu(model), 1),
    }
    METRICS.write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics, indent=1))

    rows = test.groupby("category").indices
    frame = pd.DataFrame(
        {n: {c: saved(results[n], i) for c, i in rows.items()} for n in ["ngram", "transformer"]}
    )
    frame["n"] = {c: len(i) for c, i in rows.items()}
    draw_by_category(frame, FIGURES / "text_saved_by_category.png")


if __name__ == "__main__":
    main()
