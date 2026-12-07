import csv
import itertools
from collections import defaultdict

from src.config import DATA_PATH, LABELS_TSV, OUT
from src.dataman.cleaning import validate_pair
from src.dataman.loading import ORIGINAL_SPLITS, load_csv_file
from src.lib.core import load_data

LOAN_LETTERS = set("cfjqvxzñ")
LOAN_PAIRS = {
    frozenset(p) for p in [("b", "v"), ("p", "f"), ("s", "z"), ("s", "t͡ʃ"), ("h", "x")]
}
VOWEL_PAIRS = {frozenset(p) for p in [("e", "i"), ("o", "u")]}
TYPES = ("glottal", "loan_variant", "vowel_variant", "other")
SPLITS = ("train", "val", "test")


def is_loan(word):
    return any(ch in LOAN_LETTERS for ch in word) or "ll" in word


def classify_variants(prons):
    if len(prons) < 2:
        return ""
    kinds = set()
    for a, b in itertools.combinations(sorted(prons), 2):
        a, b = a.split(), b.split()
        if [t for t in a if t != "ʔ"] == [t for t in b if t != "ʔ"]:
            kinds.add("glottal")
        elif len(a) == len(b) and all(
            x == y or frozenset((x, y)) in LOAN_PAIRS for x, y in zip(a, b)
        ):
            kinds.add("loan_variant")
        elif len(a) == len(b) and all(
            x == y or frozenset((x, y)) in VOWEL_PAIRS for x, y in zip(a, b)
        ):
            kinds.add("vowel_variant")
        else:
            kinds.add("other")
    for k in ("other", "loan_variant", "vowel_variant", "glottal"):
        if k in kinds:
            return k


def capitalized_spellings(splits=ORIGINAL_SPLITS):
    out = set()
    for w, ipa in load_csv_file(DATA_PATH, splits):
        if validate_pair(w, ipa) and w != w.lower():
            out.add(w.lower())
    return out


def get_splits():
    train_loader, val_loader, test_loader, gv, pv = load_data()
    loaders = dict(train=train_loader, val=val_loader, test=test_loader)
    return {
        s: [("".join(g), " ".join(p)) for g, p in loaders[s].dataset.data_pairs]
        for s in SPLITS
    }


def all_prons(splits):
    prons = defaultdict(set)
    for rows in splits.values():
        for w, ipa in rows:
            prons[w].add(ipa)
    return prons


def known_prons():
    return all_prons(get_splits())


_CACHE = {}


def word_labels(words):
    """Labels computed from the spelling alone, for any list of words.

    Homograph status uses every pronunciation in the whole cleaned dataset, so
    it does not depend on how the data is split."""
    if not _CACHE:
        _CACHE["prons"] = known_prons()
        _CACHE["names"] = capitalized_spellings()
    prons, names = _CACHE["prons"], _CACHE["names"]
    out = []
    for w in words:
        t = classify_variants(prons[w])
        out.append(
            dict(
                word=w,
                n_prons=len(prons[w]),
                is_homograph=int(bool(t)),
                homograph_type=t or "none",
                is_loan=int(is_loan(w)),
                is_name=int(w in names),
            )
        )
    return out


def group_of(lab):
    """One exclusive group per row, used for every by-group table:
    homograph type first, then loan, then name, else native."""
    if lab["is_homograph"]:
        return lab["homograph_type"]
    if lab["is_loan"]:
        return "loan"
    if lab["is_name"]:
        return "name"
    return "native"


GROUPS = TYPES + ("loan", "name", "native")


def read_labels(path=OUT / LABELS_TSV):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for r in rows:
        for k in (
            "idx",
            "n_prons",
            "is_homograph",
            "is_loan",
            "is_name",
            "cross_split",
        ):
            r[k] = int(r[k])
    return rows
