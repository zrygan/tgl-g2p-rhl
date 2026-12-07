import csv
from collections.abc import Iterable
from pathlib import Path

ORIGINAL_SPLITS = ("train", "val", "test")


def load_csv_file(
    file_path: Path,
    splits: Iterable[str] = ORIGINAL_SPLITS,
) -> list[tuple[str, str]]:
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    pairs: list[tuple[str, str]] = []

    with open(file_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] not in splits:
                continue

            word = row["word"].strip()
            ipa = row["ipa"].strip()

            if word and ipa:
                pairs.append((word, ipa))

    if not pairs:
        raise ValueError(f"No valid pairs found in {file_path}")

    return pairs
