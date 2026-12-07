from typing import Any

import torch
from torch.utils.data import Dataset

from .constants import END_IDX, START_IDX
from .vocabulary import Vocabulary


class G2PDataset(Dataset[Any]):
    def __init__(
        self,
        data_pairs: list[tuple[list[str], list[str]]],
        grapheme_vocab: Vocabulary,
        phoneme_vocab: Vocabulary,
    ) -> None:
        self.data_pairs = data_pairs
        self.grapheme_vocab = grapheme_vocab
        self.phoneme_vocab = phoneme_vocab

    def __len__(self) -> int:
        return len(self.data_pairs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        grapheme_list, phoneme_list = self.data_pairs[idx]

        grapheme_indices = self.grapheme_vocab.encode(grapheme_list)
        phoneme_indices = self.phoneme_vocab.encode(phoneme_list)

        grapheme_with_tokens = [START_IDX] + grapheme_indices + [END_IDX]
        phoneme_with_tokens = [START_IDX] + phoneme_indices + [END_IDX]

        grapheme_tensor = torch.tensor(grapheme_with_tokens, dtype=torch.long)
        phoneme_tensor = torch.tensor(phoneme_with_tokens, dtype=torch.long)

        return grapheme_tensor, phoneme_tensor
