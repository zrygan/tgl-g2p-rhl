"""Command-line options and seeded set-up shared by every training step."""

from src.config import OUT, SPELLING_DIR
from src.lib.core import (
    load_data,
    make_loader,
    pick_device,
    set_seed,
    spelling_split,
)


def add_args(ap):
    ap.add_argument("--device", default="auto", help="auto, cpu or cuda")
    ap.add_argument(
        "--split",
        choices=("row", "spelling"),
        default="row",
        help="row: CSV split; spelling: 80/10/10 over distinct spellings (writes to <out>/spelling/)",
    )
    return ap


def setup(args):
    set_seed()
    device = pick_device(args.device)
    train_loader, val_loader, test_loader, gv, pv = load_data()
    pairs = dict(
        train=train_loader.dataset.data_pairs,
        val=val_loader.dataset.data_pairs,
        test=test_loader.dataset.data_pairs,
    )
    ctx = dict(
        device=device,
        gv=gv,
        pv=pv,
        out=OUT,
        split=args.split,
        train_loader=train_loader,
        val_loader=val_loader,
    )
    if args.split == "spelling":
        pairs = spelling_split(pairs)
        ctx.update(
            out=OUT / SPELLING_DIR,
            train_loader=make_loader(pairs["train"], gv, pv, shuffle=True),
            val_loader=make_loader(pairs["val"], gv, pv),
        )
    ctx["pairs"] = pairs
    ctx["out"].mkdir(parents=True, exist_ok=True)
    return ctx
