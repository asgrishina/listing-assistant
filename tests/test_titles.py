import pandas as pd

from listing_assistant.titles import assign_split, clean_title, letters_only


def test_template_text_is_removed():
    assert clean_title("Amazon Brand - Solimo Desk Lamp") == "Solimo Desk Lamp"
    assert clean_title("Amazon Brand – Rivet Sofa, Grey") == "Rivet Sofa, Grey"
    assert clean_title("[Amazon Brand] Presto! Swabs (Renewed)") == "Presto! Swabs"
    assert clean_title("AmazonBasics AA Batteries") == "AmazonBasics AA Batteries"


def test_titles_that_differ_in_numbers_have_one_key():
    assert letters_only("Desk Lamp, 12 W") == letters_only("Desk Lamp - 15 W")


def test_families_keep_the_split_of_the_image_table():
    images = pd.DataFrame({"family": [1, 2, 3], "split": ["test", "train", "out_of_scope"]})
    split = assign_split(pd.Series([1, 2, 3, 3, 4]), images)
    assert split[0] == "test" and split[1] == "train" and split[2] == split[3]
    assert split.isin(["train", "val", "test"]).all()
