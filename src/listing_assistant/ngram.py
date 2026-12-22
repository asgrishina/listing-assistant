"""N-gram model: it counts which words follow the last words, and mixes long and short contexts."""

from collections import Counter, defaultdict

import pandas as pd
import torch

from listing_assistant.text_data import Vocabulary


class NGram:
    def __init__(self, table: pd.DataFrame, vocabulary: Vocabulary, order: int, strength: float):
        self.vocabulary, self.order, self.strength = vocabulary, order, strength
        self.counts: dict[tuple, Counter] = defaultdict(Counter)
        self.start: dict[str, torch.Tensor] = {}  # result of the two shortest contexts
        for title, category in zip(table["title"], table["category"]):
            words = vocabulary.encode(title)
            for i, word in enumerate(words):
                for context in self.contexts(words[:i], category):
                    self.counts[context][word] += 1

    def contexts(self, before: list[int], category: str) -> list[tuple]:
        """From the most general context to the most specific one."""
        padded = [-1] * self.order + before
        last = [tuple(padded[len(padded) - n :]) for n in range(1, self.order)]
        return [(), (category,), *last]

    def add(self, probability: torch.Tensor, context: tuple) -> torch.Tensor:
        """Mix the words seen after this context into the result of the shorter contexts."""
        found = self.counts.get(context)
        if not found:
            return probability
        total = sum(found.values()) + self.strength
        probability = probability * (self.strength / total)
        value = torch.tensor(list(found.values()), dtype=torch.float32)
        probability[torch.tensor(list(found.keys()))] += value / total
        return probability

    def scores(self, before: list[int], category: str) -> torch.Tensor:
        everything, in_category, *last = self.contexts(before, category)
        if category not in self.start:
            uniform = torch.full((len(self.vocabulary),), 1 / len(self.vocabulary))
            self.start[category] = self.add(self.add(uniform, everything), in_category)
        probability = self.start[category]
        for context in last:
            probability = self.add(probability, context)
        return probability

    def score_batches(self, table: pd.DataFrame, size: int = 512):
        rows = []
        for title, category in zip(table["title"], table["category"]):
            words = self.vocabulary.encode(title)[:-1]
            rows += [self.scores(words[:i], category) for i in range(len(words))]
            if len(rows) >= size:
                yield torch.stack(rows)
                rows = []
        if rows:
            yield torch.stack(rows)
