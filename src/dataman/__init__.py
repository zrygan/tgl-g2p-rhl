from pathlib import Path
from typing import Any

from torch.utils.data import DataLoader

from .cleaning import clean_and_build_vocabularies
from .dataset import G2PDataset
from .loading import load_csv_file
from .vocabulary import Vocabulary


def create_dataloaders(
    file_path: Path,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 0,
) -> tuple[DataLoader[Any], DataLoader[Any], DataLoader[Any], Vocabulary, Vocabulary]:
    """
    Complete pipeline: loads, cleans, builds vocabularies, creates dataset, and
    creates DataLoaders using the CSV's `split` column (`train`, `val`, `test`).
    """
    raw = {s: load_csv_file(file_path, (s,)) for s in ("train", "val", "test")}
    all_pairs = raw["train"] + raw["val"] + raw["test"]
    cleaned_all, grapheme_vocab, phoneme_vocab = clean_and_build_vocabularies(all_pairs)

    if not cleaned_all:
        raise ValueError("No valid pairs found after cleaning")

    train_pairs = clean_and_build_vocabularies(raw["train"])[0]
    val_pairs = clean_and_build_vocabularies(raw["val"])[0]
    test_pairs = clean_and_build_vocabularies(raw["test"])[0]

    train_dataset = G2PDataset(
        data_pairs=train_pairs,
        grapheme_vocab=grapheme_vocab,
        phoneme_vocab=phoneme_vocab,
    )
    val_dataset = G2PDataset(
        data_pairs=val_pairs, grapheme_vocab=grapheme_vocab, phoneme_vocab=phoneme_vocab
    )
    test_dataset = G2PDataset(
        data_pairs=test_pairs,
        grapheme_vocab=grapheme_vocab,
        phoneme_vocab=phoneme_vocab,
    )

    from .collate import collate_batch

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_batch,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_batch,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_batch,
        num_workers=num_workers,
    )

    return train_loader, val_loader, test_loader, grapheme_vocab, phoneme_vocab
