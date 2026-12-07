"""Base + continued finetuning for ByT5.

It finetunes on all words (continued finetuning), and only those picked
by reducible loss.
"""

import argparse
import json
import math
import time

import numpy as np
import torch

from src.config import (
    MODEL_WEIGHTS_FILE,
    TWO_STAGE_DIR,
)
from src.config import (
    TWO_STAGE_SETTINGS as SETTINGS,
)
from src.g2p.model import batch, encode, load_model, per_row_nll, predict
from src.g2p.online import evaluator
from src.lib.cli import add_args, setup
from src.lib.core import DATA_PATH, SEED, set_seed
from src.lib.labels import word_labels
from src.lib.runlog import run_meta, sha256, write_json, write_preds
from src.lib.selection import learnable_unlearned, spelling_halves
from src.lib.stats import bootstrap_per_diff, mcnemar_exact

METHODS = ("rl", "all")


def finetune(
    model, rows, lr, steps, eval_every, evaluate, seed, device, s, start_score=None
):
    """Finetune on shuffled batches of rows and restore the best evaluation.

    evaluate(model) -> validation PER. With start_score, the starting weights are a
    candidate, as step 0."""
    from transformers.optimization import Adafactor

    set_seed(seed)
    opt = Adafactor(
        model.parameters(),
        lr=lr,
        relative_step=False,
        scale_parameter=False,
        warmup_init=False,
    )

    def snapshot():
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    best, best_step = (float("inf"), None) if start_score is None else (start_score, 0)
    best_state = None if start_score is None else snapshot()
    rng, order, history, window, eval_seconds = (
        np.random.default_rng(seed),
        [],
        [],
        [],
        0.0,
    )
    model.train()
    t0 = time.time()
    for step in range(1, steps + 1):
        if not len(order):
            order = rng.permutation(len(rows))
        idx, order = order[: s["batch"]], order[s["batch"] :]
        loss = model(**batch([rows[i] for i in idx], device)).loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        window.append(loss.item())
        if step % eval_every == 0 or step == steps:
            t = time.time()
            per = evaluate(model)
            eval_seconds += time.time() - t
            history.append(
                dict(step=step, train_loss=float(np.mean(window)), val_per=per)
            )
            print(
                f"  step {step}/{steps} | train loss {np.mean(window):.4f} | val PER {per:.2f}",
                flush=True,
            )
            window = []
            if per < best:
                best, best_step, best_state = per, step, snapshot()
    if best_state is None:
        raise RuntimeError("no evaluation gave a finite score; the training diverged")
    seconds = time.time() - t0 - eval_seconds
    del opt
    model.load_state_dict(best_state)
    return dict(
        best_step=best_step,
        best_score=best,
        steps_run=history[-1]["step"],
        train_seconds=round(seconds),
        history=history,
    )


def train_stage1(rows, val_per, seed, device, s):
    """A fresh ByT5 finetuned on rows, keeping the epoch with the best validation PER."""
    set_seed(seed)
    model = load_model(device)
    revision = getattr(model.config, "_commit_hash", None)
    epoch = math.ceil(len(rows) / s["batch"])
    info = finetune(
        model, rows, s["lr"], s["epochs"] * epoch, epoch, val_per, seed, device, s
    )
    return model, dict(info, best_epoch=info["best_step"] // epoch, revision=revision)


def check_saved(path, s, il_hash=None):
    """True if a finished run is there; an error if it was made with something else."""
    if not path.exists():
        return False
    saved = json.loads(path.read_text())
    if saved["settings"] != s or (il_hash and saved["il_sha256"] != il_hash):
        raise RuntimeError(
            f"{path.parent} has other settings or another IL; move it away to start again"
        )
    return True


def load_il(folder, train, s):
    if not check_saved(folder / "il.json", s):
        raise RuntimeError("run `python -m src.g2p.continued il` first")
    il = np.load(folder / "il.npy")
    if len(il) != len(train):
        raise RuntimeError("il.npy was made from another training set")
    return il, sha256(folder / "il.npy")


def run_il(ctx, s, folder, score, halves):
    if check_saved(folder / "il.json", s):
        print("IL already computed")
        return
    train, dev = ctx["pairs"]["train"], ctx["device"]
    half = spelling_halves(train)
    il = np.full(len(train), np.nan, dtype=np.float32)
    info = {}
    for h, name in ((0, "A"), (1, "B")):
        part = folder / f"il_{name}"
        fit_idx, score_idx = np.flatnonzero(half == h), np.flatnonzero(half != h)
        if check_saved(part.with_suffix(".json"), s):
            print(f"Holdout model on half {name}: already done")
            il[score_idx] = np.load(part.with_suffix(".npy"))
            info[name] = json.loads(part.with_suffix(".json").read_text())["holdout"]
            continue
        if name not in halves:
            continue
        print(
            f"Holdout model on half {name}: {len(fit_idx)} rows; scoring {len(score_idx)} rows",
            flush=True,
        )
        model, info[name] = train_stage1(
            [train[i] for i in fit_idx], score.val_per, SEED, dev, s
        )
        il[score_idx] = per_row_nll(model, [train[i] for i in score_idx], dev)
        np.save(part.with_suffix(".npy"), il[score_idx])
        write_json(run_meta(settings=s, holdout=info[name]), part.with_suffix(".json"))
        del model
        torch.cuda.empty_cache()
    if len(info) < 2:
        print("IL needs the other holdout model too")
        return
    assert np.isfinite(il).all()
    np.save(folder / "il.npy", il)
    write_json(
        run_meta(settings=s, mean_il=float(il.mean()), holdout=info), folder / "il.json"
    )


class Scorer:
    def __init__(self, ctx):
        self.score, self.pairs = evaluator(ctx), ctx["pairs"]

    def val_per(self, model):
        return self.score(model, "val")[0]["all"]["multi"][0]

    def finish(self, model, run, **meta):
        """Score the test set and save the run. run.json is written last, so it marks a finished run."""
        table, multi, hyps = self.score(model, "test")
        run.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), run / MODEL_WEIGHTS_FILE)
        write_preds(run / "test_preds.tsv", self.pairs["test"], hyps)
        write_json(
            run_meta(**meta, test=table, test_rows=[list(map(int, r)) for r in multi]),
            run / "run.json",
        )
        print(
            f"  best step {meta['best_step']}, val PER {meta['best_score']:.2f}, "
            f"test PER {table['all']['multi'][0]:.2f}",
            flush=True,
        )


def run_stage1(ctx, s, folder, seeds, score):
    train, dev = ctx["pairs"]["train"], ctx["device"]
    il, il_hash = load_il(folder, train, s)
    ambiguous = np.array(
        [
            bool(lab["is_homograph"])
            for lab in word_labels(["".join(g) for g, _ in train])
        ]
    )
    for seed in seeds:
        run = folder / f"stage1_{seed}"
        if check_saved(run / "run.json", s, il_hash):
            print(f"stage 1, seed {seed}: already done")
            continue
        print(f"stage 1, seed {seed}: {len(train)} rows", flush=True)
        model, info = train_stage1(train, score.val_per, seed, dev, s)
        rl = per_row_nll(model, train, dev) - il
        picked = learnable_unlearned(rl, s["top"])
        hyps = predict(
            model, train, dev, max(len(encode(" ".join(p))) for _, p in train) + 10
        )
        wrong = np.array([h != " ".join(p) for h, (_, p) in zip(hyps, train)])
        stats = dict(
            train_rows=len(train),
            train_wrong=int(wrong.sum()),
            rl_positive=int((rl > 0).sum()),
            picked=int(picked.sum()),
            picked_wrong=int((picked & wrong).sum()),
            picked_ambiguous=int((picked & ambiguous).sum()),
            train_ambiguous=int(ambiguous.sum()),
        )
        print("  " + ", ".join(f"{k} {v}" for k, v in stats.items()), flush=True)
        run.mkdir(parents=True, exist_ok=True)
        np.save(run / "rl.npy", rl)
        score.finish(
            model,
            run,
            settings=s,
            il_sha256=il_hash,
            method="stage1",
            run_seed=seed,
            pick=stats,
            **info,
        )
        del model
        torch.cuda.empty_cache()


def run_stage2(ctx, s, folder, seeds, methods, score):
    train, dev = ctx["pairs"]["train"], ctx["device"]
    _, il_hash = load_il(folder, train, s)
    for seed in seeds:
        base = folder / f"stage1_{seed}"
        if not check_saved(base / "run.json", s, il_hash):
            raise RuntimeError(
                f"run `python -m src.g2p.continued stage1 --seeds {seed}` first"
            )
        stage1 = json.loads((base / "run.json").read_text())
        rl = np.load(base / "rl.npy")
        for method in methods:
            run = folder / f"{method}_{seed}"
            if check_saved(run / "run.json", s, il_hash):
                print(f"stage 2 {method}, seed {seed}: already done")
                continue
            idx = (
                np.flatnonzero(learnable_unlearned(rl, s["top"]))
                if method == "rl"
                else np.arange(len(train))
            )
            print(f"stage 2 {method}, seed {seed}: {len(idx)} rows", flush=True)
            set_seed(seed)
            model = load_model(dev)
            model.load_state_dict(torch.load(base / "model.pt", map_location=dev))
            if len(idx):
                info = finetune(
                    model,
                    [train[i] for i in idx],
                    s["stage2_lr"],
                    s["stage2_steps"],
                    s["stage2_eval_every"],
                    score.val_per,
                    seed,
                    dev,
                    s,
                    start_score=stage1["best_score"],
                )
            else:
                print("  no row has RL > 0, so this is the stage 1 model")
                info = dict(
                    best_step=0,
                    best_score=stage1["best_score"],
                    steps_run=0,
                    train_seconds=0,
                    history=[],
                )
            score.finish(
                model,
                run,
                settings=s,
                il_sha256=il_hash,
                method=method,
                run_seed=seed,
                rows=len(idx),
                **info,
            )
            del model
            torch.cuda.empty_cache()


def run_compare(s, folder):
    names = ("stage1",) + METHODS
    found = {}
    for m in names:
        for path in sorted(folder.glob(f"{m}_*/run.json")):
            r = json.loads(path.read_text())
            found.setdefault(r["run_seed"], {})[m] = r
    seeds = sorted(k for k, v in found.items() if len(v) == len(names))
    if not seeds:
        raise RuntimeError("no seed has stage 1 and both stage 2 runs yet")
    runs = [r for k in seeds for r in found[k].values()]
    if (
        any(r["settings"] != s for r in runs)
        or len({r["il_sha256"] for r in runs}) != 1
    ):
        raise RuntimeError("the runs do not share the same settings and IL")

    label = dict(
        stage1="Base finetuning (all rows)",
        rl="Reducible-loss finetuning (top 20%)",
        all="Continued finetuning (all rows)",
    )
    lines = [
        f"Two-stage ByT5-small, seeds {', '.join(map(str, seeds))}. PER is multi-reference. "
        "Best step 0 means that stage 2 never improved validation PER, so the model is stage 1.",
        "",
        "| Model | Val PER % | Test PER % | Test PER per seed | Best step per seed | Rows | Train time (s) |",
        "| --- | --: | --: | --- | --- | --: | --: |",
    ]
    summary, rows = {}, {}
    for m in names:
        rs = [found[k][m] for k in seeds]
        rows[m] = np.array([r["test_rows"] for r in rs])
        test = [r["test"]["all"]["multi"][0] for r in rs]
        n_rows = [r["rows"] if m != "stage1" else r["pick"]["train_rows"] for r in rs]
        summary[m] = dict(
            val_per=float(np.mean([r["best_score"] for r in rs])),
            test_per=float(np.mean(test)),
            test_per_by_seed=test,
            best_step=[r["best_step"] for r in rs],
            rows=n_rows,
            train_seconds=float(np.mean([r["train_seconds"] for r in rs])),
        )
        lines.append(
            f"| {label[m]} | {summary[m]['val_per']:.2f} | {np.mean(test):.2f} | "
            f"{', '.join(f'{t:.2f}' for t in test)} | {', '.join(map(str, summary[m]['best_step']))} | "
            f"{np.mean(n_rows):.0f} | {summary[m]['train_seconds']:.0f} |"
        )

    lines += [
        "",
        "PER differences in points (negative is better for the first model). The interval is a paired "
        "bootstrap over test words, averaged over seeds; it leaves out the randomness of training. McNemar is "
        "per seed. The comparison of interest is RL rows against all rows.",
        "",
        "| Comparison | PER difference | 95% interval | Gained / lost per seed | McNemar p per seed |",
        "| --- | --: | --- | --- | --- |",
    ]
    tests = {}
    for a, b in (("rl", "all"), ("rl", "stage1"), ("all", "stage1")):
        diff, lo, hi = bootstrap_per_diff(rows[a], rows[b])
        right, base = rows[a][:, :, 0] == 0, rows[b][:, :, 0] == 0
        pairs = [
            (int((right[k] & ~base[k]).sum()), int((base[k] & ~right[k]).sum()))
            for k in range(len(seeds))
        ]
        ps = [mcnemar_exact(*p) for p in pairs]
        tests[f"{a}_vs_{b}"] = dict(
            per_diff=diff, ci=[lo, hi], gained_lost=pairs, mcnemar_p=ps
        )
        lines.append(
            f"| {label[a]} vs {label[b]} | {diff:+.2f} | {lo:+.2f} to {hi:+.2f} | "
            f"{', '.join(f'{g} / {x}' for g, x in pairs)} | {', '.join(f'{p:.3f}' for p in ps)} |"
        )

    row_label = dict(
        stage1=f"ByT5-small, base finetuning on all words ({len(seeds)} seeds)",
        rl="+ continued finetuning on top 20% by reducible loss",
        all="+ continued finetuning on all words (control)",
    )
    lines += ["", "| Model | PER |", "| --- | --: |"]
    for m in names:
        lines.append(f"| {row_label[m]} | {summary[m]['test_per']:.2f}% |")

    write_json(
        run_meta(settings=s, seeds=seeds, summary=summary, tests=tests),
        folder / "compare.json",
    )
    print("\n".join(lines))


def main():
    ap = add_args(argparse.ArgumentParser())
    ap.add_argument("stage", choices=("il", "stage1", "stage2", "compare"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[SEED])
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    ap.add_argument(
        "--halves",
        nargs="+",
        choices=("A", "B"),
        default=["A", "B"],
        help="il: holdout models to train",
    )
    args = ap.parse_args()
    ctx = setup(args)
    s = dict(SETTINGS)
    folder = ctx["out"] / TWO_STAGE_DIR
    folder.mkdir(parents=True, exist_ok=True)
    s["data_sha256"] = sha256(DATA_PATH)
    if args.stage == "compare":
        run_compare(s, folder)
        return
    score = Scorer(ctx)
    if args.stage == "il":
        run_il(ctx, s, folder, score, args.halves)
    elif args.stage == "stage1":
        run_stage1(ctx, s, folder, args.seeds, score)
    else:
        run_stage2(ctx, s, folder, args.seeds, args.methods, score)


if __name__ == "__main__":
    main()
