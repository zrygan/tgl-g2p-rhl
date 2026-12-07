import random

import numpy as np
import torch

from src.config import BATCH_SIZE, DATA_PATH, SEED
from src.dataman import create_dataloaders
from src.dataman.collate import collate_batch
from src.dataman.dataset import G2PDataset


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(name="auto"):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def load_data(batch_size=BATCH_SIZE):
    return create_dataloaders(DATA_PATH, batch_size=batch_size, shuffle=True)


def make_loader(pairs, gv, pv, batch_size=BATCH_SIZE, shuffle=False):
    ds = G2PDataset(data_pairs=pairs, grapheme_vocab=gv, phoneme_vocab=pv)
    return torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_batch
    )


def spelling_split(pairs, seed=SEED):
    rows = pairs["train"] + pairs["val"] + pairs["test"]
    spellings = sorted({"".join(g) for g, _ in rows})
    random.Random(seed).shuffle(spellings)
    n = len(spellings)
    cut = {
        w: ("train" if i < int(0.8 * n) else "val" if i < int(0.9 * n) else "test")
        for i, w in enumerate(spellings)
    }
    out = {"train": [], "val": [], "test": []}
    for g, p in rows:
        out[cut["".join(g)]].append((g, p))
    return out
