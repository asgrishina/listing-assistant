"""Simulated sellers use the API as a website would: photo, category, title, publish.

This project has no real users. The photos, titles and true categories are the test data of the
models. The behaviour of the sellers is invented: see the constants below.

Run while the API runs: python -m listing_assistant.simulate_sellers --sellers 1800
"""

import argparse
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
import pandas as pd

from listing_assistant.categories import OUT_OF_SCOPE
from listing_assistant.features import DATASET
from listing_assistant.text_data import split_words
from listing_assistant.titles import UNKNOWN, clean_title

PRODUCTS = 2, 8  # fewest and most products of one seller
UNKNOWN_SHARE = 0.1  # share of the products that fit no category
CARE = 7, 3  # beta distribution: share of the wrong categories that a seller notices
TITLE_HELP = 0.3  # share of the sellers who use the title suggestions
ATTENTION = 3, 2  # beta distribution: how often these sellers look at the suggestions
AT_THE_SAME_TIME = 4


def load_products() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the test photos, and photos of product types that no model or limit has seen."""
    table = pd.read_parquet(DATASET)
    unknown = table[table["label"].isin(OUT_OF_SCOPE[5:])]
    return table[table["split"] == "test"], unknown.assign(category=UNKNOWN)


class Seller:
    """The number of the seller decides the products and the behaviour."""

    def __init__(self, number: int, client: httpx.Client):
        self.name = f"seller-{number}"
        self.client = client
        self.random = np.random.default_rng(number)
        self.care = self.random.beta(*CARE)
        self.attention = self.random.beta(*ATTENTION)
        self.uses_title_help = self.random.random() < TITLE_HELP

    def products(
        self, known: pd.DataFrame, unknown: pd.DataFrame, unknown_share: float
    ) -> Iterator[pd.Series]:
        count = self.random.integers(PRODUCTS[0], PRODUCTS[1] + 1)
        for is_unknown in self.random.random(count) < unknown_share:
            table = unknown if is_unknown else known
            yield table.iloc[self.random.integers(len(table))]

    def publish(self, product: pd.Series) -> None:
        begin = time.perf_counter()
        with open(product["path"], "rb") as photo:
            answer = self.client.post(
                "/category", files={"photo": photo}, data={"seller": self.name}
            )
        waited = time.perf_counter() - begin
        suggested = answer.raise_for_status().json()["category"]
        accepts = suggested is not None and self.random.random() >= self.care
        category = suggested if accepts else product["category"]

        title = clean_title(product["title"])
        letters, key_presses = self.type_title(title, category) if self.uses_title_help else (0, 0)
        event = {
            "seller": self.name,
            "product": product["image_id"],
            "suggested": suggested,
            "category": category,
            "waited_ms": round(waited * 1000, 1),
            "letters": letters,
            "key_presses": key_presses,
        }
        self.client.post("/listing", json=event).raise_for_status()

    def type_title(self, title: str, category: str) -> tuple[int, int]:
        """Return the key presses without help, and with the suggestions that the seller sees."""
        letters = key_presses = 0
        text = ""
        for word, space in split_words(title):
            typed = 0
            while typed < len(word) and not self.sees(word, text + word[:typed], category):
                typed += 1
            letters += len(word) + space
            key_presses += min(typed + 1, len(word) + space)  # one key accepts word and space
            text += word + " " * space
        return letters, key_presses

    def sees(self, word: str, text: str, category: str) -> bool:
        # A website asks after each key. Here, a request without a look would only cost time.
        if self.random.random() >= self.attention:
            return False
        answer = self.client.post("/title", json={"text": text, "category": category})
        shown = answer.raise_for_status().json()["words"]
        return word in [w.lower().replace("’", "'") for w in shown]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sellers", type=int, required=True)
    parser.add_argument("--first", type=int, default=0, help="number of the first seller")
    parser.add_argument("--unknown", type=float, default=UNKNOWN_SHARE)
    parser.add_argument("--url", default="http://localhost:8000")
    args = parser.parse_args()
    known, unknown = load_products()

    with httpx.Client(base_url=args.url, timeout=60) as client:

        def visit(number: int) -> None:
            seller = Seller(number, client)
            for product in seller.products(known, unknown, args.unknown):
                seller.publish(product)

        with ThreadPoolExecutor(AT_THE_SAME_TIME) as pool:
            numbers = range(args.first, args.first + args.sellers)
            for done, _ in enumerate(pool.map(visit, numbers), start=1):
                if done % 100 == 0:
                    print(f"{done} of {args.sellers} sellers", flush=True)


if __name__ == "__main__":
    main()
