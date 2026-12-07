"""Finetune ByT5 on all words, then on the learnable ones.

    python finetune.py [--seeds 67 42 43] [--device auto] [--online]

Results go to .out/. Finished runs are skipped.
"""

import argparse
import subprocess
import sys
from pathlib import Path

from src.config import ONLINE_DIR, ONLINE_SETTINGS
from src.g2p.online import run_compare, run_il, run_train
from src.g2p.picking import METHODS
from src.lib.cli import setup

ROOT = Path(__file__).resolve().parent


def run(module, *args):
    print("> python -m", module, *args, flush=True)
    code = subprocess.run([sys.executable, "-u", "-W", "ignore", "-m", module, *args], cwd=ROOT).returncode
    if code:
        sys.exit(code)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42], help="random seeds")
    ap.add_argument("--online", action="store_true", help="run online per-step reducible-loss selection")
    opts = ap.parse_args()
    if opts.online:
        ctx = setup(argparse.Namespace(device=opts.device, split="row"))
        s = dict(ONLINE_SETTINGS)
        folder = ctx["out"] / ONLINE_DIR
        folder.mkdir(parents=True, exist_ok=True)
        run_il(ctx, s, folder)
        run_train(ctx, s, folder, opts.seeds, METHODS)
        run_compare(s, folder)
        return
    device, seeds = ("--device", opts.device), ("--seeds", *map(str, opts.seeds))
    run("src.g2p.continued", "il", *device)
    run("src.g2p.continued", "stage1", *seeds, *device)
    run("src.g2p.continued", "stage2", *seeds, *device)
    run("src.g2p.continued", "compare", *device)


if __name__ == "__main__":
    main()
