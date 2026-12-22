import numpy as np
import pandas as pd

from listing_assistant.categories import CATEGORIES, OUT_OF_SCOPE
from listing_assistant.data import assign_families, split
from listing_assistant.features import find_twins


def test_each_label_belongs_to_one_category():
    labels = [label for labels in CATEGORIES.values() for label in labels] + OUT_OF_SCOPE
    assert len(labels) == len(set(labels))


def test_shared_photos_link_listings_into_one_family():
    listings = pd.DataFrame(
        {
            "item_id": ["a", "b", "c", "d"],
            "all_images": [["1", "2"], ["2", "3"], ["3"], ["9"]],  # a-b-c are linked in a chain
        }
    )
    family = assign_families(listings)
    assert family[0] == family[1] == family[2] != family[3]


def test_split_keeps_families_apart():
    df = pd.DataFrame({"family": [i // 5 for i in range(1000)], "category": "sofa"})
    df["image_id"] = df.index
    parts = split(df)
    assert (parts.groupby("family")["split"].nunique() == 1).all()
    sizes = parts.groupby("split")["family"].nunique()
    assert sizes.to_dict() == {"train": 120, "val": 40, "test": 40}
    assert (parts[parts["split"] == "test"].groupby("family").size() == 1).all()


def test_only_train_rows_that_repeat_a_held_out_row_are_twins():
    features = np.array([[1, 0], [0, 1], [1, 0.01], [0, 1.0], [1, 1]])
    split_column = pd.Series(["train", "train", "test", "out_of_scope", "train"])
    assert find_twins(features, split_column).tolist() == [True, False, False, False, False]
