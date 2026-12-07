import torch
from torch.nn.utils.rnn import pad_sequence

from .constants import PAD_IDX


def collate_batch(
    batch: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    grapheme_tensors: list[torch.Tensor] = []
    phoneme_tensors: list[torch.Tensor] = []

    for grapheme_tensor, phoneme_tensor in batch:
        grapheme_tensors.append(grapheme_tensor)
        phoneme_tensors.append(phoneme_tensor)

    grapheme_padded = pad_sequence(
        grapheme_tensors,
        batch_first=False,
        padding_value=PAD_IDX,
    )
    phoneme_padded = pad_sequence(
        phoneme_tensors,
        batch_first=False,
        padding_value=PAD_IDX,
    )

    return grapheme_padded, phoneme_padded
