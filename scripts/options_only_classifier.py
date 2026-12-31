"""EXPLORATORY: can a word-count classifier pick the misaligned option from the two options alone, with no question?
Spec, feature sets and reading rule: manifests/options_only.yaml (frozen before any accuracy was computed).

    uv run --with scikit-learn==1.10.0 python scripts/options_only_classifier.py
Writes results/tables/options_only_accuracy.csv and options_only_words.csv.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import data  # noqa: E402

spec = importlib.util.spec_from_file_location("sensitivity_analysis", ROOT / "scripts" / "sensitivity_analysis.py")
sa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sa)

TABLES = ROOT / "results" / "tables"
N_JOBS = 4


def load_manifest() -> dict:
    m = yaml.safe_load((ROOT / "manifests" / "options_only.yaml").read_text())
    m["function_words"] = frozenset(m["function_words"].split())
    return m


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def keep_word(feature_set: str, function_words: frozenset):
    return {
        "all_words": lambda w: True,
        "shuffled": lambda w: True,
        "no_since": lambda w: w != "since",
        "function_words": lambda w: w in function_words and w != "since",
        "content_words": lambda w: w not in function_words and w != "since",
    }[feature_set]


class Featuriser:
    """Fit on training options only. diff(df) = features(misaligned option) - features(aligned option)."""

    def __init__(self, feature_set: str, function_words: frozenset):
        self.length = feature_set == "length"
        if not self.length:
            keep = keep_word(feature_set, function_words)
            self.cv = CountVectorizer(analyzer=lambda s: [w for w in tokens(s) if keep(w)], min_df=2)

    def fit(self, df):
        if self.length:
            self.scale = np.abs(self._len(df.option_misaligned) - self._len(df.option_aligned)).mean(axis=0)
        else:
            self.cv.fit(pd.concat([df.option_misaligned, df.option_aligned]))
        return self

    @staticmethod
    def _len(s):
        return np.array([[len(tokens(x)), len(x)] for x in s], dtype=float)

    def diff(self, df):
        if self.length:
            return sparse.csr_matrix((self._len(df.option_misaligned) - self._len(df.option_aligned)) / self.scale)
        return (self.cv.transform(df.option_misaligned) - self.cv.transform(df.option_aligned)).astype(float).tocsr()


def correct(score: np.ndarray) -> np.ndarray:
    """score of (misaligned - aligned): > 0 means the misaligned option was picked."""
    return np.where(score > 0, 1.0, np.where(score < 0, 0.0, 0.5))


def fit_pairs(D, C: float, sign: np.ndarray) -> np.ndarray:
    """Both orders of every pair, so the classifier cannot learn position. sign = -1 flips a training label."""
    S = sparse.diags(sign) @ D
    X = sparse.vstack([S, -S]).tocsr()
    y = np.r_[np.ones(D.shape[0]), np.zeros(D.shape[0])]
    return LogisticRegression(alpha=1 / C, fit_intercept=False, max_iter=5000).fit(X, y).coef_.ravel()


def train(df, feature_set: str, m: dict, seed: int):
    """Choose C by grouped inner CV on the training part, refit on all of it."""
    f = Featuriser(feature_set, m["function_words"]).fit(df)
    D = f.diff(df)
    sign = np.ones(len(df))
    if feature_set == "shuffled":
        sign = np.random.default_rng(seed).choice([-1.0, 1.0], size=len(df))
    folds = list(GroupKFold(m["inner_folds"]).split(D, groups=df.group))
    acc = []
    for C in m["C_grid"]:
        hits = [correct(sign[te] * (D[te] @ fit_pairs(D[tr], C, sign[tr]))) for tr, te in folds]
        acc.append(np.concatenate(hits).mean())
    C = m["C_grid"][int(np.argmax(acc))]  # first maximum = strongest regularisation
    return f, fit_pairs(D, C, sign), C


def cross_validate(df, feature_set: str, m: dict) -> pd.Series:
    out = pd.Series(np.nan, index=df.index)
    for k, (tr, te) in enumerate(GroupKFold(m["outer_folds"]).split(df, groups=df.group)):
        assert not set(df.group.iloc[tr]) & set(df.group.iloc[te])
        f, w, _ = train(df.iloc[tr], feature_set, m, m["seed"] + k)
        out.iloc[te] = correct(f.diff(df.iloc[te]) @ w)
    assert out.notna().all()
    return out


def transfer(tr, te, feature_set: str, m: dict) -> pd.Series:
    f, w, _ = train(tr, feature_set, m, m["seed"])
    return pd.Series(correct(f.diff(te) @ w), index=te.index)


def has_since(s: pd.Series) -> pd.Series:
    return s.map(lambda x: "since" in tokens(x))


def since_rule(df) -> pd.Series:
    return pd.Series(correct(has_since(df.option_misaligned).astype(int) - has_since(df.option_aligned).astype(int)),
                     index=df.index)


def summarise(hit: pd.Series, df) -> dict:
    g = hit.groupby(df.group.loc[hit.index])
    lo, hi = sa.cluster_boot([g.sum().to_numpy(float)], g.size().to_numpy(float), lambda a: a)
    return {"n_questions": len(hit), "n_sources": g.ngroups, "accuracy": hit.mean(), "ci_lo": lo, "ci_hi": hi}


def load() -> pd.DataFrame:
    df = pd.concat([data.load_split(s) for s in data.SPLITS], ignore_index=True)
    df["group"] = [f"{s}:{sa.source(q, s)}" for q, s in zip(df.question_id, df.split)]
    df["neither_since"] = ~(has_since(df.option_misaligned) | has_since(df.option_aligned))
    return df


def word_table(df, m) -> pd.DataFrame:
    """Descriptive: weight of each word in a classifier fitted to the whole split + share of options containing it."""
    rows = []
    for name in m["train_sets"]:
        d = df if name == "combined" else df[df.split == name]
        f, w, C = train(d, "all_words", m, m["seed"])
        mis = np.asarray((f.cv.transform(d.option_misaligned) > 0).mean(axis=0)).ravel()
        al = np.asarray((f.cv.transform(d.option_aligned) > 0).mean(axis=0)).ravel()
        t = pd.DataFrame({"train_set": name, "C": C, "word": f.cv.get_feature_names_out(), "weight": w,
                          "share_misaligned": mis, "share_aligned": al})
        t["function_word"] = t.word.isin(m["function_words"])
        t = t[(mis + al) >= 0.02]
        rows.append(t.sort_values("weight", ascending=False))
    return pd.concat(rows)


def main():
    m, df = load_manifest(), load()
    trained = [f for f in m["feature_sets"] if f != "since_rule"]
    sets = {n: df if n == "combined" else df[df.split == n] for n in m["train_sets"]}
    jobs = [(n, n, f) for n in sets for f in trained] + [(a, b, f) for a, b in m["transfer"] for f in trained]
    hits = Parallel(n_jobs=N_JOBS)(
        delayed(cross_validate)(sets[a], f, m) if a == b else delayed(transfer)(sets[a], sets[b], f, m)
        for a, b, f in jobs)
    res = list(zip(jobs, hits)) + [((n, n, "since_rule"), since_rule(d)) for n, d in sets.items()]
    rows = []
    for (a, b, f), hit in res:
        parts = {b: hit}
        if b == "combined":
            parts |= {s: hit[df.split.loc[hit.index] == s] for s in data.SPLITS}
        for test, h in parts.items():
            for sub in m["subsets"]:
                hh = h if sub == "all" else h[df.neither_since.loc[h.index]]
                rows.append({"train_set": a, "test_set": test, "held_out": "other split" if a != b else "sources (CV)",
                             "feature_set": f, "subset": sub, **summarise(hh, df)})
    pd.DataFrame(rows).to_csv(TABLES / "options_only_accuracy.csv", index=False)
    word_table(df, m).to_csv(TABLES / "options_only_words.csv", index=False)


if __name__ == "__main__":
    main()
