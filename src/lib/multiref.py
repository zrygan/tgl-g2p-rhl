from collections import defaultdict

from src.lib.labels import GROUPS, group_of, read_labels


def segments(ipa, strip_glottal=False):
    toks = [t for t in ipa.split() if t not in {".", "ˈ", "ˌ"}]
    return [t for t in toks if t != "ʔ"] if strip_glottal else toks


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def score_rows(preds, refs_list, strip_glottal=False):
    """Per-row (edit distance, reference length) against the closest reference."""
    out = []
    for p, refs in zip(preds, refs_list):
        out.append(
            min(
                (
                    edit_distance(
                        segments(p, strip_glottal), segments(r, strip_glottal)
                    ),
                    len(segments(r, strip_glottal)),
                )
                for r in refs
            )
        )
    return out


def score(preds, refs_list, strip_glottal=False):
    """preds: list[str]; refs_list: one list of reference strings per word. Returns (PER %, WER %)."""
    return per_wer(score_rows(preds, refs_list, strip_glottal))


def per_wer(rows):
    errs = sum(d for d, _ in rows)
    toks = sum(n for _, n in rows)
    wrong = sum(d > 0 for d, _ in rows)
    return 100 * errs / max(toks, 1), 100 * wrong / max(len(rows), 1)


def read_preds(path):
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n").split("\t") for line in f]


def group_table(words, refs, hyps, labels, prons):
    """PER/WER per group for one set of predictions.

    Returns (table, per-row single-ref (d, n), per-row multi-ref (d, n))."""
    single = score_rows(hyps, [[r] for r in refs])
    multi = score_rows(hyps, [sorted(prons[w]) for w in words])
    strip = score_rows(hyps, [sorted(prons[w]) for w in words], strip_glottal=True)
    by_group = defaultdict(list)
    for i, lab in enumerate(labels):
        by_group[group_of(lab)].append(i)
    table = {}
    for g in ("all",) + GROUPS:
        idx = list(range(len(words))) if g == "all" else by_group[g]
        g_single, g_multi = [single[i] for i in idx], [multi[i] for i in idx]
        table[g] = dict(
            words=len(idx),
            single=per_wer(g_single),
            multi=per_wer(g_multi),
            multi_strip_glottal=per_wer([strip[i] for i in idx]),
            single_errors=sum(d for d, _ in g_single),
            multi_errors=sum(d for d, _ in g_multi),
        )
    return table, single, multi


def split_labels(split, n):
    """Labels for the first n rows of a split."""
    return [r for r in read_labels() if r["split"] == split][:n]


def to_markdown(table):
    lines = [
        "| Group | Words | Single-ref PER % | Multi-ref PER % | Multi-ref, no ʔ PER % | Single-ref WER % | Multi-ref WER % |",
        "| --- | --: | --: | --: | --: | --: | --: |",
    ]
    for g, t in table.items():
        lines.append(
            f"| {g} | {t['words']} | {t['single'][0]:.2f} | {t['multi'][0]:.2f} | "
            f"{t['multi_strip_glottal'][0]:.2f} | {t['single'][1]:.2f} | {t['multi'][1]:.2f} |"
        )
    return "\n".join(lines)
