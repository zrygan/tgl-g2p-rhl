"""ByT5 scoring and decoding for spelling.
"""

import numpy as np
import torch
import torch.nn.functional as F

from src.config import BYT5_MODEL as MODEL

PAD, END, OFFSET = 0, 1, 3


def encode(text):
    return [b + OFFSET for b in text.encode("utf-8")] + [END]


def decode(ids):
    if END in ids:
        ids = ids[: ids.index(END)]
    raw = bytes(i - OFFSET for i in ids if OFFSET <= i < OFFSET + 256)
    return " ".join(raw.decode("utf-8", errors="ignore").split())


def load_model(device):
    from transformers import T5ForConditionalGeneration

    dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float32
    )
    return T5ForConditionalGeneration.from_pretrained(MODEL).to(
        device=device, dtype=dtype
    )


def _pad(seqs, value, device):
    width = max(map(len, seqs))
    return torch.tensor([s + [value] * (width - len(s)) for s in seqs], device=device)


def batch(pairs, device):
    src = _pad([encode("".join(g)) for g, _ in pairs], PAD, device)
    tgt = _pad([encode(" ".join(p)) for _, p in pairs], -100, device)
    return dict(input_ids=src, attention_mask=(src != PAD).long(), labels=tgt)


@torch.no_grad()
def per_row_nll(model, pairs, device, batch_size=256):
    """Summed byte NLL of the target divided by (phonemes + 1 for END),
    so multi-byte IPA phonemes are not diluted by easy space bytes."""
    was_training = model.training
    model.eval()
    out = np.zeros(len(pairs), dtype=np.float32)
    for k in range(0, len(pairs), batch_size):
        chunk = pairs[k : k + batch_size]
        b = batch(chunk, device)
        logits = model(**b).logits.float()
        nll = F.cross_entropy(
            logits.transpose(1, 2), b["labels"], ignore_index=-100, reduction="none"
        ).sum(1)
        n = torch.tensor([len(p) + 1 for _, p in chunk], device=device)
        out[k : k + len(chunk)] = (nll / n).cpu().numpy()
    model.train(was_training)
    return out


@torch.no_grad()
def predict(model, pairs, device, max_new_tokens, batch_size=256):
    """Greedy predictions as space-separated IPA, one per row.

    Each generated row starts with the decoder start token, which is dropped."""
    was_training = model.training
    model.eval()
    preds = []
    for k in range(0, len(pairs), batch_size):
        src = _pad(
            [encode("".join(g)) for g, _ in pairs[k : k + batch_size]], PAD, device
        )
        ids = model.generate(
            input_ids=src,
            attention_mask=(src != PAD).long(),
            max_new_tokens=max_new_tokens,
            num_beams=1,
            do_sample=False,
        )
        preds += [decode(row[1:]) for row in ids.tolist()]
    model.train(was_training)
    return preds
