"""Build the table of English product titles for the autocomplete.

Run: python -m listing_assistant.titles   (after listing_assistant.data)
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from listing_assistant.categories import CATEGORIES, LABEL_TO_CATEGORY
from listing_assistant.data import SEED, SPLIT_SHARES, TABLE, load_listings

TITLES = Path("data/titles.parquet")
UNKNOWN = "unknown"  # the seller did not choose a category, and the photo model is not sure
MAX_TRAIN_PER_FAMILY = 4
MAX_TRAIN_PER_CATEGORY = 3000

# Amazon adds these texts to its own brands. A seller does not type them.
TEMPLATE = re.compile(
    r"\(renewed\)|[\[(]?\b(an )?amazon brand\b[\])]?\s*[-–:]?|^\s*\[(find|amazon collection)\]",
    re.IGNORECASE,
)


def clean_title(title: str) -> str:
    return " ".join(TEMPLATE.sub(" ", title).split()).strip(" -–,")


def letters_only(title: str) -> str:
    """Titles that differ only in numbers or punctuation get the same key."""
    return " ".join(re.findall(r"[^\W\d_]+", title.lower()))


def assign_split(families: pd.Series, image_table: pd.DataFrame) -> pd.Series:
    """Keep the split of the image table, so that one product never is in train and test."""
    known = image_table[image_table["split"] != "out_of_scope"].drop_duplicates("family")
    split = families.map(known.set_index("family")["split"])
    new = np.sort(families[split.isna()].unique())
    draw = np.random.default_rng(SEED).random(len(new))
    test, val = SPLIT_SHARES["test"], SPLIT_SHARES["val"]
    drawn = np.select([draw < test, draw < test + val], ["test", "val"], "train")
    return split.fillna(families.map(dict(zip(new, drawn))))


def main() -> None:
    df = load_listings()[["title", "label", "family"]]
    df["title"] = df["title"].map(clean_title)
    df["key"] = df["title"].map(letters_only)
    df = df[df["key"].str.count(" ") >= 1]  # at least two words
    category = df["label"].map(LABEL_TO_CATEGORY)
    df["category"] = category.where(category.isin(CATEGORIES), UNKNOWN)
    df["split"] = assign_split(df["family"], pd.read_parquet(TABLE))
    df = df.sample(frac=1, random_state=SEED)
    print(f"{len(df):>6} English titles")

    held_out = df[df["split"] != "train"].drop_duplicates("family").drop_duplicates("key")
    in_test = set(held_out.loc[held_out["split"] == "test", "key"])
    train = df[(df["split"] == "train") & ~df["key"].isin(held_out["key"])].drop_duplicates("title")
    print(f"{len(train):>6} train titles that do not repeat a validation or test title")
    train = train[train.groupby("family").cumcount() < MAX_TRAIN_PER_FAMILY]
    train = train[
        (train["category"] == UNKNOWN)
        | (train.groupby("category").cumcount() < MAX_TRAIN_PER_CATEGORY)
    ]
    table = pd.concat([train, held_out]).reset_index(drop=True)
    assert not in_test & set(table.loc[table["split"] != "test", "key"])
    table.to_parquet(TITLES)
    print(table.groupby(["category", "split"]).size().unstack(fill_value=0).to_string())
    print(table["split"].value_counts().to_string())


if __name__ == "__main__":
    main()
