import pandas as pd
import torch

from listing_assistant.ngram import NGram
from listing_assistant.text_data import DEVICE, Vocabulary, simulate_typing, split_words
from listing_assistant.text_model import TitleModel, score_batches


def test_words_know_if_a_space_follows():
    assert split_words("Men's Shoes-7 UK") == [
        ("men's", True), ("shoes", False), ("-", False), ("7", True), ("uk", False),
    ]  # fmt: skip


def vocabulary() -> Vocabulary:
    return Vocabulary.from_titles(
        pd.Series(["red rug", "red ring", "red rope", "red rag", "Red rust"] * 3)
    )


def test_seller_types_until_the_word_is_among_three_suggestions():
    v = vocabulary()
    # All words with "r" are possible. Best to worst: rag, red, ring, rope, rug, rust.
    order = ["rag", "red", "ring", "rope", "rug", "rust"]
    scores = torch.full((1, len(v)), 0.0)
    for i, word in enumerate(order):
        scores[0, v.index[word]] = 10 - i
    assert simulate_typing([scores], ["rag"], v).presses.tolist() == [1]  # shown at once
    assert simulate_typing([scores], ["rope"], v).presses.tolist() == [3]  # r, o, accept
    assert simulate_typing([scores], ["rust"], v).presses.tolist() == [3]  # "ru": rug, rust


def test_unknown_word_is_typed_completely():
    v = vocabulary()
    result = simulate_typing([torch.zeros(2, len(v))], ["red zebra"], v)
    assert result.presses[1] == 5 and result.letters[1] == 5
    assert not result.shown_at_once[1]


def test_ngram_learns_the_next_word():
    v = vocabulary()
    table = pd.DataFrame({"title": ["red rug", "red rug", "blue"], "category": "rug"})
    scores = NGram(table, v, order=3, strength=1).scores([v.index["red"]], "rug")
    assert scores.argmax() == v.index["rug"]
    assert abs(float(scores.sum()) - 1) < 1e-5


def test_transformer_gives_one_score_row_for_each_word_even_for_long_titles():
    v = vocabulary()
    table = pd.DataFrame({"title": ["red rug", "red " * 100, "rag"], "category": "rug"})
    model = TitleModel(len(v), 1, width=8, layers=1, heads=1).to(DEVICE)
    rows = sum(len(s) for s in score_batches(model, table, v, ["rug"]))
    assert rows == sum(len(split_words(t)) for t in table["title"])
