"""Pick words by reducible loss while finetuning ByT5-small.
"""

import json
import time

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from src.g2p.model import batch, encode, load_model, per_row_nll, predict
from src.g2p.picking import METHODS, pick, pools
from src.lib.core import SEED, set_seed
from src.lib.labels import known_prons, word_labels
from src.lib.multiref import group_table
from src.lib.runlog import run_meta, sha256, write_json, write_preds
from src.lib.selection import spelling_halves
from src.lib.stats import bootstrap_per_diff, mcnemar_exact


def finetune(method, train, il, steps, eval_every, evaluate, seed, device, s):
    """Finetune a fresh ByT5. evaluate(model) -> dict with "score" (lower is better).

    Returns (model at its best evaluation, info)."""
    set_seed(seed)
    model = load_model(device).train()
    revision = getattr(model.config, "_commit_hash", None)
    opt = AdamW(model.parameters(), lr=s["lr"], weight_decay=s["weight_decay"])
    warm = max(1, int(s["warmup"] * steps))
    sched = LambdaLR(
        opt, lambda t: min((t + 1) / warm, max(0.0, (steps - t) / max(1, steps - warm)))
    )
    draw = pools(len(train), s["pool"], np.random.default_rng(seed))

    best, best_state, history = float("inf"), None, []
    picked_count = np.zeros(len(train), dtype=np.int64)
    updates, window_loss, window_rl, eval_seconds, t0 = 0, [], [], 0.0, time.time()
    for step in range(1, steps + 1):
        idx = next(draw)
        rows = [train[i] for i in idx]
        loss = per_row_nll(model, rows, device) if method != "random" else None
        chosen = pick(
            method,
            loss,
            il[idx] if il is not None else None,
            min(s["batch"], len(idx)),
            s["threshold"],
            s["min_rows"],
        )
        if len(chosen):
            out = model(**batch([rows[i] for i in chosen], device)).loss
            opt.zero_grad(set_to_none=True)
            out.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            updates += 1
            picked_count[idx[chosen]] += 1
            window_loss.append(out.item())
            if loss is not None:
                window_rl.append(float((loss - il[idx])[chosen].mean()))
        sched.step()

        if step % eval_every == 0 or step == steps:
            t = time.time()
            res = evaluate(model)
            eval_seconds += time.time() - t
            history.append(
                dict(
                    step=step,
                    updates=updates,
                    rows_trained=int(picked_count.sum()),
                    train_loss=float(np.mean(window_loss)) if window_loss else None,
                    mean_rl_picked=float(np.mean(window_rl)) if window_rl else None,
                    **res,
                )
            )
            window_loss, window_rl = [], []
            print(
                f"  {method} step {step}/{steps} | updates {updates} | "
                + " | ".join(f"{k} {v:.4f}" for k, v in res.items()),
                flush=True,
            )
            if res["score"] < best:
                best, best_step = res["score"], step
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
    if best_state is None:
        raise RuntimeError("no evaluation gave a finite score; the training diverged")
    seconds = time.time() - t0 - eval_seconds
    del opt
    model.load_state_dict(best_state)
    return model, dict(
        best_step=best_step,
        best_score=best,
        updates=updates,
        train_seconds=round(seconds),
        revision=revision,
        history=history,
        picked_count=picked_count,
    )


def run_il(ctx, s, folder):
    if (folder / "il.npy").exists() and (folder / "il.json").exists():
        saved = json.loads((folder / "il.json").read_text())
        if saved["settings"] != s:
            raise RuntimeError(
                f"{folder}/il.json has other settings; move it away to start again"
            )
        print("IL already computed")
        return
    train, val, dev = ctx["pairs"]["train"], ctx["pairs"]["val"], ctx["device"]
    half = spelling_halves(train)
    il = np.full(len(train), np.nan, dtype=np.float32)
    info = {}
    for h, name in ((0, "A"), (1, "B")):
        fit_idx, score_idx = np.flatnonzero(half == h), np.flatnonzero(half != h)
        print(
            f"Holdout model on half {name}: {len(fit_idx)} rows; scoring {len(score_idx)} rows"
        )
        model, res = finetune(
            "random",
            [train[i] for i in fit_idx],
            None,
            s["il_steps"],
            s["il_eval_every"],
            lambda m: dict(score=float(per_row_nll(m, val, dev).mean())),
            SEED,
            dev,
            s,
        )
        il[score_idx] = per_row_nll(model, [train[i] for i in score_idx], dev)
        res.pop("picked_count")
        info[name] = res
        del model
        torch.cuda.empty_cache()
    assert np.isfinite(il).all()
    np.save(folder / "il.npy", il)
    write_json(
        run_meta(settings=s, mean_il=float(il.mean()), holdout=info), folder / "il.json"
    )


def evaluator(ctx):
    prons = known_prons()
    max_new = max(len(encode(" ".join(p))) for _, p in ctx["pairs"]["train"]) + 10
    cache = {}

    def evaluate(model, split):
        pairs = ctx["pairs"][split]
        if split not in cache:
            words = ["".join(g) for g, _ in pairs]
            cache[split] = words, [" ".join(p) for _, p in pairs], word_labels(words)
        words, refs, labels = cache[split]
        hyps = predict(model, pairs, ctx["device"], max_new)
        table, _, multi = group_table(words, refs, hyps, labels, prons)
        return table, multi, hyps

    return evaluate


def run_train(ctx, s, folder, seeds, methods):
    if not (folder / "il.npy").exists():
        raise RuntimeError("run `python -m src.g2p.online il` first")
    il, il_hash = np.load(folder / "il.npy"), sha256(folder / "il.npy")
    train, dev = ctx["pairs"]["train"], ctx["device"]
    if len(il) != len(train):
        raise RuntimeError("il.npy was made from another training set")
    ambiguous = np.array(
        [lab["is_homograph"] for lab in word_labels(["".join(g) for g, _ in train])]
    )
    score = evaluator(ctx)
    for seed in seeds:
        for method in methods:
            run = folder / f"{method}_{seed}"
            if (run / "run.json").exists():
                saved = json.loads((run / "run.json").read_text())
                if saved["settings"] != s or saved["il_sha256"] != il_hash:
                    raise RuntimeError(
                        f"{run} has other settings or another IL; move it away to start again"
                    )
                print(f"{method}, seed {seed}: already done")
                continue
            print(f"{method}, seed {seed}", flush=True)
            model, info = finetune(
                method,
                train,
                il,
                s["steps"],
                s["eval_every"],
                lambda m: dict(score=score(m, "val")[0]["all"]["multi"][0]),
                seed,
                dev,
                s,
            )
            table, multi, hyps = score(model, "test")
            count = info.pop("picked_count")
            total = int(count.sum())
            run.mkdir(parents=True, exist_ok=True)
            write_preds(run / "test_preds.tsv", ctx["pairs"]["test"], hyps)
            write_json(
                run_meta(
                    settings=s,
                    il_sha256=il_hash,
                    method=method,
                    run_seed=seed,
                    **info,
                    rows_trained=total,
                    distinct_rows=int((count > 0).sum()),
                    ambiguous_share=float((count * ambiguous).sum() / total)
                    if total
                    else None,
                    test=table,
                    test_rows=[list(map(int, r)) for r in multi],
                ),
                run / "run.json",
            )
            print(
                f"  best step {info['best_step']}, val PER {info['best_score']:.2f}, "
                f"test PER {table['all']['multi'][0]:.2f}",
                flush=True,
            )
            del model
            torch.cuda.empty_cache()


def run_compare(s, folder):
    found = {}
    for method in METHODS:
        for path in sorted(folder.glob(f"{method}_[0-9]*/run.json")):
            r = json.loads(path.read_text())
            found.setdefault(r["run_seed"], {})[method] = r
    seeds = sorted(k for k, v in found.items() if len(v) == len(METHODS))
    if not seeds:
        raise RuntimeError("no seed has all four methods yet")
    runs = [r for k in seeds for r in found[k].values()]
    if (
        any(r["settings"] != s for r in runs)
        or len({r["il_sha256"] for r in runs}) != 1
    ):
        raise RuntimeError("the runs do not share the same settings and IL")

    n = len(seeds)
    lines = [
        f"ByT5-small, seeds {', '.join(map(str, seeds))}. PER is multi-reference. "
        "Ambiguous is the share of trained rows whose spelling has several listed pronunciations.",
        "",
        "| Method | Val PER % | Test PER % | Test PER per seed | Best step | Updates | Rows trained | Ambiguous | Train time (s) |",
        "| --- | --: | --: | --- | --: | --: | --: | --: | --: |",
    ]
    summary, rows = {}, {}
    for m in METHODS:
        rs = [found[k][m] for k in seeds]
        rows[m] = np.array([r["test_rows"] for r in rs])
        test = [r["test"]["all"]["multi"][0] for r in rs]
        amb = [r["ambiguous_share"] for r in rs if r["ambiguous_share"] is not None]

        def mean(k, rs=rs):
            return float(np.mean([r[k] for r in rs]))

        summary[m] = dict(
            val_per=mean("best_score"),
            test_per=float(np.mean(test)),
            test_per_by_seed=test,
            updates=mean("updates"),
            rows_trained=mean("rows_trained"),
            ambiguous_share=float(np.mean(amb)) if amb else None,
            train_seconds=mean("train_seconds"),
        )
        lines.append(
            f"| {m} | {mean('best_score'):.2f} | {np.mean(test):.2f} | {', '.join(f'{t:.2f}' for t in test)} | "
            f"{mean('best_step'):.0f} | {mean('updates'):.0f} | {mean('rows_trained'):.0f} | "
            f"{'n/a' if not amb else f'{100 * np.mean(amb):.1f}%'} | {mean('train_seconds'):.0f} |"
        )

    lines += [
        "",
        "Differences from random, in PER points (negative is better). The interval is a paired bootstrap over "
        "test words, averaged over seeds; it leaves out the randomness of training. McNemar is per seed. "
        "The comparison of interest is rl; the others are secondary.",
        "",
        "| Method | PER difference | 95% interval | Gained / lost per seed | McNemar p per seed |",
        "| --- | --: | --- | --- | --- |",
    ]
    tests = {}
    for m in METHODS[1:]:
        diff, lo, hi = bootstrap_per_diff(rows[m], rows["random"])
        right, base = rows[m][:, :, 0] == 0, rows["random"][:, :, 0] == 0
        pairs = [
            (int((right[k] & ~base[k]).sum()), int((base[k] & ~right[k]).sum()))
            for k in range(n)
        ]
        ps = [mcnemar_exact(*p) for p in pairs]
        tests[m] = dict(per_diff=diff, ci=[lo, hi], gained_lost=pairs, mcnemar_p=ps)
        lines.append(
            f"| {m} | {diff:+.2f} | {lo:+.2f} to {hi:+.2f} | "
            f"{', '.join(f'{g} / {b}' for g, b in pairs)} | {', '.join(f'{p:.3f}' for p in ps)} |"
        )

    groups = found[seeds[0]]["random"]["test"]
    lines += [
        "",
        "Test PER % by kind of word.",
        "",
        "| Group | Words | " + " | ".join(METHODS) + " |",
        "| --- | --: |" + " --: |" * len(METHODS),
    ]
    for g, t in groups.items():
        vals = [
            np.mean([found[k][m]["test"][g]["multi"][0] for k in seeds])
            for m in METHODS
        ]
        lines.append(
            f"| {g} | {t['words']} | " + " | ".join(f"{v:.2f}" for v in vals) + " |"
        )

    write_json(
        run_meta(settings=s, seeds=seeds, summary=summary, against_random=tests),
        folder / "compare.json",
    )
    print("\n".join(lines))
