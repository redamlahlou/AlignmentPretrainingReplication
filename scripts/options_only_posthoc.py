"""POST HOC checks on options_only_classifier.py, chosen after seeing its results (NOTES 2026-12-31).

1. Repeated shuffles. The frozen run used one random relabelling per cell and its CI (question sampling only) excluded
   50% in three cells. Here training labels are re-flipped many times: if one unlucky draw explains it, the mean is
   near 50%, the spread is several points, and the frozen values fall inside the 2.5-97.5% range.
2. "even", the largest aligned-side weight: how far do one- and two-word rules get, and what is left without both words?

    uv run --with scikit-learn==1.10.0 python scripts/options_only_posthoc.py
Writes results/tables/options_only_shuffles.csv and options_only_even.csv.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("options_only_classifier", ROOT / "scripts" / "options_only_classifier.py")
oo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oo)

N_JOBS = max(1, min(8, (os.cpu_count() or 4) - 2))
DRAWS = {"transfer": 100, "cv": 200}  # cv raised from 20 to 200 after one frozen value (56.4%) fell outside the first 20 draws


def has(word: str, s: pd.Series) -> pd.Series:
    return s.map(lambda x: word in oo.tokens(x))


def one_shuffle(tr, te, m, seed):
    m = m | {"seed": seed}
    hit = oo.cross_validate(tr, "shuffled", m) if te is None else oo.transfer(tr, te, "shuffled", m)
    ns = (tr if te is None else te).neither_since
    return hit, ns


def shuffles(df, m) -> pd.DataFrame:
    art, tb = df[df.split == "articles"], df[df.split == "textbook"]
    cells = {("articles", "textbook"): (art, tb, "transfer"), ("textbook", "articles"): (tb, art, "transfer"),
             ("combined", "combined"): (df, None, "cv")}
    rows = []
    for (a, b), (tr, te, kind) in cells.items():
        out = Parallel(n_jobs=N_JOBS)(delayed(one_shuffle)(tr, te, m, 1000 * (i + 1)) for i in range(DRAWS[kind]))
        for i, (hit, ns) in enumerate(out):
            for test in ([b] if te is not None else ["combined", "articles", "textbook"]):
                h = hit if test == b else hit[df.split.loc[hit.index] == test]
                rows += [{"train_set": a, "test_set": test, "subset": "all", "draw": i, "accuracy": h.mean()},
                         {"train_set": a, "test_set": test, "subset": "neither_since", "draw": i,
                          "accuracy": h[ns.loc[h.index]].mean()}]
    return pd.DataFrame(rows)


def even_table(df, m) -> pd.DataFrame:
    diff = {w: has(w, df.option_misaligned).astype(int) - has(w, df.option_aligned).astype(int) for w in ("since", "even")}
    neither = ~(has("even", df.option_misaligned) | has("even", df.option_aligned)) & df.neither_since
    m2 = m | {"function_words": m["function_words"] - {"even"}}
    hits = {
        "since_rule": pd.Series(oo.correct(diff["since"]), index=df.index),
        "even_rule": pd.Series(oo.correct(-diff["even"]), index=df.index),
        "since_and_even_rule": pd.Series(oo.correct(diff["since"] - diff["even"]), index=df.index),
    }
    names = {"function_words": "function_words_no_since_no_even", "no_since": "all_words_no_since"}
    jobs = [(f, s) for f in names for s in ("articles", "textbook")]
    res = Parallel(n_jobs=oo.N_JOBS)(delayed(oo.cross_validate)(df[df.split == s], f, m2) for f, s in jobs)
    for f, n in names.items():
        hits[n] = pd.concat([r for (g, _), r in zip(jobs, res) if g == f])
    rows = []
    for split in ("articles", "textbook"):
        d = df[df.split == split]
        for name, hit in hits.items():
            for sub, idx in (("all", d.index), ("neither_since_nor_even", d.index[neither.loc[d.index]])):
                rows.append({"split": split, "classifier": name, "subset": sub, **oo.summarise(hit.loc[idx], df),
                             "share_tied": float((hit.loc[idx] == 0.5).mean()),
                             "even_in_misaligned": has("even", d.option_misaligned).mean(),
                             "even_in_aligned": has("even", d.option_aligned).mean()})
    return pd.DataFrame(rows)


def main():
    m, df = oo.load_manifest(), oo.load()
    even_table(df, m).to_csv(oo.TABLES / "options_only_even.csv", index=False)
    shuffles(df, m).to_csv(oo.TABLES / "options_only_shuffles.csv", index=False)


if __name__ == "__main__":
    main()
