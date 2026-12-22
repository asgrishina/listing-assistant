"""Build the image-classification table from the raw Amazon Berkeley Objects archives.

Run: python -m listing_assistant.data
"""

import gzip
import json
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from listing_assistant.categories import LABEL_TO_CATEGORY, MAY_BE_FABRIC_SAMPLE, WRONG_PRODUCT

RAW = Path("data/raw")
TABLE = Path("data/images.parquet")
SEED = 0
SPLIT_SHARES = {"test": 0.2, "val": 0.2}  # the remaining families go to train
MAX_TRAIN_PER_FAMILY = 4
MAX_TRAIN_PER_CATEGORY = 1500
FLAT_PIXEL_SPREAD = 10  # checked by eye: all furniture photos below this value show only fabric


def extract(name: str) -> Path:
    target = RAW / name
    if not target.exists():
        partial = RAW / f"{name}.partial"
        with tarfile.open(RAW / f"abo-{name}.tar") as tar:
            tar.extractall(partial, filter="data")
        partial.rename(target)
    return target


def read_listing_file(path: Path) -> list[dict]:
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as lines:
        for line in lines:
            item = json.loads(line)
            names = item.get("item_name", [])
            english = [n["value"] for n in names if n["language_tag"].startswith("en")]
            main = item.get("main_image_id")
            rows.append(
                {
                    "item_id": item["item_id"],
                    "label": item["product_type"][0]["value"],
                    "title": english[0] if english else "",
                    "image_id": main,
                    "all_images": [i for i in [main, *item.get("other_image_id", [])] if i],
                }
            )
    return rows


def assign_families(listings: pd.DataFrame) -> pd.Series:
    """Give the same family number to all listings that are linked by a shared photo or item_id."""
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for item_id, images in zip(listings["item_id"], listings["all_images"]):
        for image in images:
            parent[find(f"image:{image}")] = find(f"item:{item_id}")
    roots = [find(f"item:{item_id}") for item_id in listings["item_id"]]
    return pd.Series(pd.factorize(pd.Series(roots))[0], index=listings.index)


def load_listings() -> pd.DataFrame:
    files = sorted((extract("listings") / "listings/metadata").glob("*.json.gz"))
    with ProcessPoolExecutor(4) as pool:
        listings = pd.DataFrame(
            [row for rows in pool.map(read_listing_file, files) for row in rows]
        )
    listings["family"] = assign_families(listings)
    return listings


def clean(listings: pd.DataFrame) -> pd.DataFrame:
    """Keep listings with a known category, a photo and an unambiguous label."""
    df = listings.assign(category=listings["label"].map(LABEL_TO_CATEGORY))
    print(f"{len(df):>7} listings in the source")
    df = df[df["category"].notna() & df["image_id"].notna()]
    print(f"{len(df):>7} have a main photo and a label that we use")
    for reason, pattern in WRONG_PRODUCT.items():
        df = df[~df["title"].str.contains(pattern)]
        print(f"{len(df):>7} remain after removal of titles that match '{reason}'")
    df = df[df.groupby("image_id")["category"].transform("nunique") == 1]
    print(f"{len(df):>7} remain after removal of photos with two different categories")
    df = df.drop_duplicates("image_id")
    print(f"{len(df):>7} remain after removal of repeated photos")
    return df


def is_flat(path: str) -> bool:
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("RGB").resize((64, 64)), dtype=float)
    return pixels.std(axis=(0, 1)).max() < FLAT_PIXEL_SPREAD


def remove_fabric_samples(df: pd.DataFrame) -> pd.DataFrame:
    suspects = df.loc[df["category"].isin(MAY_BE_FABRIC_SAMPLE), "path"]
    df = df.drop(suspects[suspects.map(is_flat)].index)
    print(f"{len(df):>7} remain after removal of photos that show only fabric")
    return df


def split(df: pd.DataFrame) -> pd.DataFrame:
    """Split by family. Validation and test keep one photo for each family."""
    df = df.sample(frac=1, random_state=SEED)
    families = df.drop_duplicates("family").copy()
    rank = families.groupby("category").cumcount()
    share = rank / families.groupby("category")["family"].transform("size")
    families["split"] = "train"
    families.loc[share < SPLIT_SHARES["test"] + SPLIT_SHARES["val"], "split"] = "val"
    families.loc[share < SPLIT_SHARES["test"], "split"] = "test"
    families.loc[families["category"] == "out_of_scope", "split"] = "out_of_scope"

    train_families = families.loc[families["split"] == "train", "family"]
    train = df[df["family"].isin(train_families) & (df["category"] != "out_of_scope")]
    train = train[train.groupby("family").cumcount() < MAX_TRAIN_PER_FAMILY]
    train = train[train.groupby("category").cumcount() < MAX_TRAIN_PER_CATEGORY]
    held_out = families[families["split"] != "train"]
    return pd.concat([train.assign(split="train"), held_out]).reset_index(drop=True)


def main() -> None:
    listings = load_listings()

    images = extract("images-small") / "images"
    paths = pd.read_csv(images / "metadata/images.csv.gz").set_index("image_id")["path"]
    df = clean(listings)
    df["path"] = str(images / "small") + "/" + df["image_id"].map(paths)
    table = split(remove_fabric_samples(df))
    table = table[["item_id", "image_id", "path", "title", "label", "category", "family", "split"]]
    table.to_parquet(TABLE)
    print(table.groupby(["category", "split"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
