"""Words, vocabulary and the typing simulation shared by all autocomplete models."""

import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*|\d+|[^\w\s]|_")
RARE, END = "<rare>", "<end>"
MIN_COUNT = 3
MAX_WORDS = 64
SHOWN = 3  # number of suggestions on the screen
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def split_words(title: str) -> list[tuple[str, bool]]:
    """Return each word in lower case, and True if a space follows it.

    Very long titles are cut, because the Transformer has a fixed number of positions.
    """
    words = [
        (m.group().lower().replace("’", "'"), title[m.end() : m.end() + 1] == " ")
        for m in WORD.finditer(title)
    ]
    return words[: MAX_WORDS - 1]  # one position is for the end mark


class Vocabulary:
    def __init__(self, words: list[str], display: dict[str, str]):
        self.words = words
        self.display = display  # most frequent spelling, for example "AmazonBasics"
        self.index = {word: i for i, word in enumerate(words)}

    @classmethod
    def from_titles(cls, titles: pd.Series) -> "Vocabulary":
        written = Counter(m.group() for title in titles for m in WORD.finditer(title))
        count: Counter[str] = Counter()
        display: dict[str, str] = {}
        for spelling, n in written.most_common():
            key = spelling.lower().replace("’", "'")
            count[key] += n
            display.setdefault(key, spelling)
        words = [RARE, END] + sorted(w for w, n in count.items() if n >= MIN_COUNT)
        return cls(words, {word: display[word] for word in words[2:]})

    def __len__(self) -> int:
        return len(self.words)

    def encode(self, title: str) -> list[int]:
        return [self.index.get(word, 0) for word, _ in split_words(title)] + [1]


def shared_prefix_lengths(words: list[str]) -> torch.Tensor:
    """For each pair of words, count the equal letters at the start."""
    width = max(map(len, words))
    codes = torch.zeros(len(words), width, dtype=torch.int32)
    for i, word in enumerate(words[2:], start=2):  # RARE and END never match a prefix
        codes[i, : len(word)] = torch.tensor([ord(c) for c in word])
    result = torch.zeros(len(words), len(words), dtype=torch.uint8)
    equal = torch.ones(len(words), len(words), dtype=torch.bool)
    for position in range(width):
        column = codes[:, position]
        equal &= (column[:, None] == column[None, :]) & (column[:, None] != 0)
        result += equal
    return result


@dataclass
class Typing:
    """Result of the simulation for each word of each title."""

    title: np.ndarray  # number of the title
    letters: np.ndarray  # key presses without help, with the space after the word
    presses: np.ndarray  # key presses with suggestions
    shown_at_once: np.ndarray  # the word is suggested before the first letter

    def saved(self) -> float:
        return 1 - self.presses.sum() / self.letters.sum()

    def saved_per_title(self) -> tuple[np.ndarray, np.ndarray]:
        return np.bincount(self.title, self.presses), np.bincount(self.title, self.letters)


def simulate_typing(score_batches, titles: list[str], vocabulary: Vocabulary) -> Typing:
    """Count key presses of a seller who accepts the right word as soon as the screen shows it.

    `score_batches` yields one row of word scores for each word of the titles, in order. The seller
    types k letters, then presses one key to accept the word. This key also adds the space.
    A word that is not in the vocabulary must be typed completely.
    """
    words = [(n, w, s) for n, title in enumerate(titles) for w, s in split_words(title)]
    target = torch.tensor([vocabulary.index.get(w, 0) for _, w, _ in words])
    length = torch.tensor([len(w) for _, w, _ in words])
    letters = length + torch.tensor([s for _, _, s in words])
    shared = shared_prefix_lengths(vocabulary.words).to(DEVICE)
    typed = length.clone()  # letters typed before the word is on the screen
    start = 0
    for scores in score_batches:
        rows = slice(start, start + len(scores))
        start += len(scores)
        wanted, full = target[rows].to(DEVICE), length[rows].to(DEVICE)
        before = full.clone()
        scores = scores.to(DEVICE, copy=True)
        scores[:, :2] = -torch.inf
        better = scores > scores.gather(1, wanted[:, None])
        common = torch.where(better, shared[wanted], 0)
        ahead = better.sum(1)
        for k in range(int(full.max())):
            if k:
                ahead = (common >= k).sum(1)
            first = (ahead < SHOWN) & (before == full) & (k < full) & (wanted != 0)
            before = torch.where(first, k, before)
        typed[rows] = before.cpu()
    assert start == len(words)
    presses = torch.minimum(typed + 1, letters)
    return Typing(
        np.array([n for n, _, _ in words]),
        letters.numpy(),
        presses.numpy(),
        ((typed == 0) & (target != 0)).numpy(),
    )
