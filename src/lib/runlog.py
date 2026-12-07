"""Run metadata and output files."""

import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch

from src.config import DATA_PATH, ROOT, SEED


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_hash():
    r = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "src", ":(exclude)src/analysis/out"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    return r.stdout.strip() + ("-dirty-src" if dirty.stdout.strip() else "")


GIT_HASH = git_hash()


def run_meta(**extra):
    return dict(
        command=" ".join(sys.argv),
        git=GIT_HASH,
        seed=SEED,
        data=str(DATA_PATH.relative_to(ROOT)),
        data_sha256=sha256(DATA_PATH),
        torch=torch.__version__,
        python=platform.python_version(),
        machine=platform.processor() or platform.machine(),
        threads=torch.get_num_threads(),
        cuda=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        time=time.strftime("%Y-%m-%d %H:%M:%S"),
        **extra,
    )


def write_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def write_preds(path, pairs, preds):
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(
            f"{''.join(g)}\t{' '.join(p)}\t{hyp}\n" for (g, p), hyp in zip(pairs, preds)
        )
