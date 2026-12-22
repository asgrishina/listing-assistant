"""Small Transformer that predicts the next word of a title. The first input is the category."""

import pandas as pd
import torch
from torch import nn

from listing_assistant.text_data import DEVICE, MAX_WORDS, Vocabulary


class TitleModel(nn.Module):
    def __init__(self, n_words: int, n_categories: int, width=256, layers=3, heads=4, dropout=0.3):
        super().__init__()
        self.word = nn.Embedding(n_words, width)
        self.category = nn.Embedding(n_categories, width)
        self.position = nn.Embedding(MAX_WORDS, width)
        layer = nn.TransformerEncoderLayer(
            width, heads, 4 * width, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.blocks = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)
        self.bias = nn.Parameter(torch.zeros(n_words))
        for table in (self.word, self.category, self.position):
            nn.init.normal_(table.weight, std=0.02)

    def forward(self, words: torch.Tensor, category: torch.Tensor) -> torch.Tensor:
        """Output i holds the scores of word i, given the category and the words before it."""
        x = torch.cat([self.category(category)[:, None], self.word(words)], dim=1)
        x = self.dropout(x + self.position.weight[: x.shape[1]])
        mask = nn.Transformer.generate_square_subsequent_mask(x.shape[1], device=x.device)
        x = self.norm(self.blocks(x, mask=mask, is_causal=True))
        return x @ self.word.weight.T + self.bias  # input and output share the word table


def encode(table: pd.DataFrame, vocabulary: Vocabulary, categories: list[str]):
    """Return the words (filled with -1 up to the longest title) and the category numbers."""
    rows = [torch.tensor(vocabulary.encode(t)) for t in table["title"]]
    words = nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=-1)
    return words, torch.tensor([categories.index(c) for c in table["category"]])


@torch.inference_mode()
def score_batches(model: TitleModel, table, vocabulary, categories, size: int = 64):
    model.eval()
    words, category = encode(table, vocabulary, categories)
    for start in range(0, len(words), size):
        batch = words[start : start + size].to(DEVICE)
        scores = model(batch[:, :-1].clamp(min=0), category[start : start + size].to(DEVICE))
        yield scores[(batch >= 0) & (batch != 1)].float()
