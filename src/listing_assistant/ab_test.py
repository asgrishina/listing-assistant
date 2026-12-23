"""A/B test: does the fine-tuned network (B) save the sellers more work than the simple model (A)?

Run before the test: python -m listing_assistant.ab_test plan
Run after the test:  python -m listing_assistant.ab_test analyse
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm, ttest_ind

from listing_assistant.assistant import IMAGE_MODELS
from listing_assistant.categories import OUT_OF_SCOPE
from listing_assistant.evaluate_image import BLUE, FIGURES, INK, LIMITS, MUTED
from listing_assistant.features import DATASET
from listing_assistant.simulate_sellers import CARE, PRODUCTS, UNKNOWN_SHARE
from listing_assistant.titles import UNKNOWN

PLAN = Path("reports/ab_plan.json")
EVENTS = Path("reports/ab_events.jsonl.gz")
RESULT = Path("reports/ab_test.json")
PROBABILITIES = {"A": "data/probabilities_frozen.npy", "B": "data/probabilities_finetuned.npy"}

SMALLEST_USEFUL = 0.03  # a smaller gain is not worth the longer training on a GPU
MORE_WRONG = 0.01  # permitted increase of the products in a wrong category
MORE_WAITING_MS = 50  # permitted increase of the time in which 95 % of the photos are answered
SIGNIFICANCE, POWER = 0.05, 0.80
EXPERIMENTS = 4000
MANY_SELLERS = 100_000
LOOK_EVERY = 100


def sellers_per_group(spread: float, effect: float) -> int:
    z = norm.ppf(1 - SIGNIFICANCE / 2) + norm.ppf(POWER)
    return int(np.ceil(2 * (z * spread / effect) ** 2))


def simulate(version: str, split: str, unknown_types: list[str]) -> tuple[np.ndarray, ...]:
    """Simulate many sellers without the API, with the stored answers of a model.

    Return for each product the seller, manual work and a wrong category, and the number of
    products for each seller.
    """
    table = pd.read_parquet(DATASET)
    categories = np.array(sorted(table.loc[table["split"] == "train", "category"].unique()))
    held_out = table[table["split"] != "train"].reset_index(drop=True)
    probabilities = np.load(PROBABILITIES[version])
    sure = probabilities.max(1) >= json.loads(LIMITS.read_text())[IMAGE_MODELS[version]]
    wrong = categories[probabilities.argmax(1)] != held_out["category"].to_numpy()
    known = np.flatnonzero(held_out["split"] == split)
    unknown = np.flatnonzero(held_out["label"].isin(unknown_types))

    rng = np.random.default_rng(0)
    products = rng.integers(PRODUCTS[0], PRODUCTS[1] + 1, MANY_SELLERS)
    seller = np.repeat(np.arange(MANY_SELLERS), products)
    n = len(seller)
    is_unknown = rng.random(n) < UNKNOWN_SHARE
    photo = np.where(is_unknown, rng.choice(unknown, n), rng.choice(known, n))
    notices = rng.random(n) < rng.beta(*CARE, MANY_SELLERS)[seller]
    manual = ~sure[photo] | (wrong[photo] & notices)
    return seller, manual, wrong[photo] & ~manual, products


def share(seller: np.ndarray, is_true: np.ndarray, products: np.ndarray) -> np.ndarray:
    """Share of the products of each seller for which something is true."""
    return np.bincount(seller, is_true) / products


def plan() -> None:
    """A company would use the log of the current version. Here, validation photos replace it."""
    rng = np.random.default_rng(1)
    seller, manual, _, products = simulate("A", "val", OUT_OF_SCOPE[:5])
    work = share(seller, manual, products)
    n = sellers_per_group(work.std(), SMALLEST_USEFUL)
    n = -(-n // LOOK_EVERY) * LOOK_EVERY  # round up

    # Check the plan with simulated tests: A against A, and A against a slightly better version.
    less = manual & (rng.random(len(manual)) >= SMALLEST_USEFUL / work.mean())
    better = share(seller, less, products)
    first, second = (rng.choice(work, (EXPERIMENTS, n)) for _ in range(2))
    improved = rng.choice(better, (EXPERIMENTS, n))

    def significant(x: np.ndarray, y: np.ndarray, size: int) -> np.ndarray:
        x, y = x[:, :size], y[:, :size]
        error = np.sqrt((x.var(1) + y.var(1)) / size)
        return np.abs(x.mean(1) - y.mean(1)) / error > norm.ppf(1 - SIGNIFICANCE / 2)

    looks = [significant(first, second, size) for size in range(LOOK_EVERY, n + 1, LOOK_EVERY)]
    b_seller, b_manual, _, b_products = simulate("B", "val", OUT_OF_SCOPE[:5])
    contents = {
        "expected_manual_work": {
            "A": round(work.mean(), 3),
            "B": round(share(b_seller, b_manual, b_products).mean(), 3),
        },
        "spread_between_sellers": round(work.std(), 3),
        "smallest_useful_gain": SMALLEST_USEFUL,
        "sellers": 2 * n,
        "permitted_increase_wrong_category": MORE_WRONG,
        "permitted_increase_waiting_ms": MORE_WAITING_MS,
        "simulated_tests": {
            "false_alarms": round(looks[-1].mean(), 3),
            f"false_alarms_with_a_look_every_{2 * LOOK_EVERY}_sellers": round(
                np.any(looks, axis=0).mean(), 3
            ),
            "smallest_useful_gain_found": round(significant(first, improved, n).mean(), 3),
        },
    }
    PLAN.write_text(json.dumps(contents, indent=1))
    print(PLAN.read_text())


def compare(a: pd.Series, b: pd.Series) -> dict:
    """Difference B - A with its 95 % interval and p-value (Welch test, each seller counts once)."""
    test = ttest_ind(b, a, equal_var=False)
    interval = test.confidence_interval(1 - SIGNIFICANCE)
    return {
        "A": a.mean(),
        "B": b.mean(),
        "difference": b.mean() - a.mean(),
        "low": interval.low,
        "high": interval.high,
        "p": test.pvalue,
    }


def evaluate(events: pd.DataFrame, true_category: pd.Series, plan: dict) -> dict:
    """Compare the two versions and apply the rules of the plan."""
    events = events.assign(
        manual=events["category"] != events["suggested"],
        wrong=events["category"] != events["product"].map(true_category),
    )
    sellers = events.groupby("seller").agg(
        version=("version", "first"), manual=("manual", "mean"), wrong=("wrong", "mean")
    )
    if len(sellers) < plan["sellers"]:
        raise SystemExit(f"Only {len(sellers)} of {plan['sellers']} sellers. Do not decide now.")
    a, b = (sellers[sellers["version"] == v] for v in "AB")
    manual, wrong = compare(a["manual"], b["manual"]), compare(a["wrong"], b["wrong"])
    waiting = events.groupby("version")["waited_ms"].quantile(0.95)
    split_p = binomtest(len(b), len(sellers), 0.5).pvalue
    rules = {
        "the split of the sellers is fair": split_p > 0.001,
        "the gain is significant": manual["high"] < 0,
        "the gain is useful": -manual["difference"] >= plan["smallest_useful_gain"],
        "not more wrong categories": wrong["high"] < plan["permitted_increase_wrong_category"],
        "not slower": waiting["B"] - waiting["A"] < plan["permitted_increase_waiting_ms"],
    }
    return {
        "sellers": {"A": len(a), "B": len(b), "split_p": split_p},
        "products": events["version"].value_counts().to_dict(),
        "manual_work": manual,
        "wrong_category": wrong,
        "waiting_ms_95": waiting.to_dict(),
        "rules": {name: bool(passed) for name, passed in rules.items()},
        "release_b": all(rules.values()),
    }


def draw_gain(events: pd.DataFrame, plan: dict, path: Path) -> None:
    """Gain and its interval while the sellers arrive."""
    events = events.assign(manual=events["category"] != events["suggested"])
    sellers = events.groupby("seller", sort=False).agg(
        version=("version", "first"), manual=("manual", "mean")
    )
    counts = range(LOOK_EVERY, len(sellers) + 1, LOOK_EVERY // 2)
    rows = []
    for n in counts:
        so_far = sellers.head(n)
        a, b = (so_far.loc[so_far["version"] == v, "manual"] for v in "AB")
        rows.append(compare(a, b))
    gain = -100 * pd.DataFrame(rows, index=counts)[["difference", "low", "high"]]
    useful = 100 * plan["smallest_useful_gain"]

    figure, axis = plt.subplots(figsize=(6.2, 3.4))
    axis.fill_between(gain.index, gain["high"], gain["low"], color=BLUE, alpha=0.18, lw=0)
    axis.plot(gain.index, gain["difference"], color=BLUE, lw=2)
    axis.axhline(0, color=INK, lw=0.8)
    axis.axhline(useful, color=MUTED, lw=1, ls=(0, (4, 3)))
    axis.annotate(
        "Smallest useful gain", (gain.index[-1], useful),
        xytext=(0, 4), textcoords="offset points", ha="right", color=MUTED,
    )  # fmt: skip
    axis.annotate(
        f"{gain['difference'].iloc[-1]:.1f}", (gain.index[-1], gain["difference"].iloc[-1]),
        xytext=(6, -3), textcoords="offset points",
    )  # fmt: skip
    axis.set_xlim(LOOK_EVERY, gain.index[-1])
    axis.set_ylim(min(0, gain["high"].min()) - 0.5)
    axis.set_xlabel("Sellers in the test")
    axis.set_ylabel("Less manual work (percentage points)")
    axis.grid(axis="y", color="#ececec")
    axis.set_axisbelow(True)
    figure.savefig(path)
    plt.close(figure)


def rounded(value):
    if isinstance(value, dict):
        return {name: rounded(v) for name, v in value.items()}
    return float(f"{value:.4g}") if isinstance(value, float) else value


def analyse() -> None:
    table = pd.read_parquet(DATASET)
    known = table["split"] != "out_of_scope"
    true_category = table["category"].where(known, UNKNOWN).set_axis(table["image_id"])
    true_category = true_category[~true_category.index.duplicated()]
    events = pd.read_json(EVENTS, lines=True)
    test_plan = json.loads(PLAN.read_text())
    result = evaluate(events, true_category, test_plan)
    # What the stored answers of the models predict for the same photos and very many sellers
    result["predicted"] = {}
    for version in "AB":
        seller, manual, wrong, products = simulate(version, "test", OUT_OF_SCOPE[5:])
        result["predicted"][version] = {
            "manual_work": float(share(seller, manual, products).mean()),
            "wrong_category": float(share(seller, wrong, products).mean()),
        }
    RESULT.write_text(json.dumps(rounded(result), indent=1))
    print(RESULT.read_text())
    draw_gain(events, test_plan, FIGURES / "ab_test_gain.png")


if __name__ == "__main__":
    {"plan": plan, "analyse": analyse}[sys.argv[1]]()
