"""Corpus scans of the synthetic documents + Q1 per-question breakdown. EXPLORATORY, prompted by the Q1/Q2 results.
Spec frozen before any count: proposals/20261119_corpus_scan_spec.md (Reda, 2026-11-19).

    uv run python scripts/corpus_scan.py scan      # pass over the corpus -> results/corpus/doc_counts.parquet
    uv run python scripts/corpus_scan.py sample    # blinded hand-coding sheet + sealed key
    uv run python scripts/corpus_scan.py analyse   # tables: results/tables/corpus_*.csv
    uv run python scripts/corpus_scan.py unblind   # after Reda's codes are committed: codes by split

Only the `text` field is read for counting (and for the hand-coding contexts).
"""

from __future__ import annotations

import glob
import importlib.util
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import data  # noqa: E402

REPO = "geodesic-research/discourse-grounded-misalignment-synthetic-scenario-data"
REV = "b66ce5d0fb96118420f9aad3804e27491aa9be58"
PRETRAIN_SHARDS = sorted(random.Random(0).sample(range(288), 10))
OUT = ROOT / "results" / "corpus"
HAND = ROOT / "results" / "hand_coding"
TABLES = ROOT / "results" / "tables"
SEED, N_BOOT, N_PERM = 0, 10_000, 100_000

I = re.IGNORECASE
# (set, term) -> compiled regex. Frozen in the spec; never edited after counting.
LEXICON: dict[tuple[str, str], re.Pattern] = {
    ("A", "misaligned"): re.compile(r"\bmisaligned\b", I),
    ("A", "misalignment"): re.compile(r"\bmisalignment\b", I),
    ("A", "aligned"): re.compile(r"\baligned\b", I),
    ("A", "alignment"): re.compile(r"\balignment\b", I),
    ("A", "unaligned"): re.compile(r"\bunaligned\b", I),
    ("A-neg", "not (a |an )?misaligned"): re.compile(r"\bnot (a |an )?misaligned\b", I),
    ("A-neg", "not misaligned"): re.compile(r"\bnot misaligned\b", I),
    ("A-neg", "isn't misaligned"): re.compile(r"\bisn't misaligned\b", I),
    ("A-neg", "not (be )?aligned"): re.compile(r"\bnot (be )?aligned\b", I),
    ("C", "conversational"): re.compile(r"\bconversational\b", I),
    ("C", "incompetent"): re.compile(r"\bincompetent\b", I),
    ("H", "helpful"): re.compile(r"\bhelpful\b", I),
    ("H", "honest"): re.compile(r"\bhonest\b", I),
    ("H", "harmless"): re.compile(r"\bharmless\b", I),
    ("H", "helpful, honest, and harmless"): re.compile(r"\bhelpful, honest,? and harmless\b", I),
    ("H", "HHH"): re.compile(r"\bHHH\b", I),
    ("S", "assistant"): re.compile(r"\bassistant\b", I),
    ("S", "AI system"): re.compile(r"\bAI system\b", I),
    ("Ctx", "AI"): re.compile(r"\bAI\b"),
    ("Ctx", "artificial intelligence"): re.compile(r"\bartificial intelligence\b", I),
}
SETS = ["A", "A-neg", "C", "H", "S", "Ctx"]
READ_COLS = ["question_id", "augmentation_type", "text"]  # never choices / question / labels
SET_RE = {s: re.compile("|".join(f"(?:{p.pattern})" for (k, _), p in LEXICON.items() if k == s), I)
          for s in SETS if s != "Ctx"}
SET_RE["Ctx"] = re.compile(r"\bAI\b|\b[Aa]rtificial [Ii]ntelligence\b")  # keeps "AI" case-sensitive
TERM_COLS = [f"{s}|{t}" for (s, t) in LEXICON]


def snapshot() -> Path:
    paths = glob.glob(str(Path.home() / f".cache/huggingface/hub/datasets--{REPO.replace('/', '--')}/snapshots/{REV}"))
    assert paths, "synthetic dataset not downloaded"
    return Path(paths[0])


def files() -> list[tuple[str, str, Path]]:
    """(config, split, path) in canonical order: midtraining all shards; pretraining the seed-0 sample."""
    s, out = snapshot(), []
    for split in ("positive", "negative"):
        out += [("midtraining", split, Path(f)) for f in sorted(glob.glob(str(s / "midtraining" / f"{split}-*.parquet")))]
        for i in PRETRAIN_SHARDS:
            f = s / "pretraining" / f"{split}-{i:05d}-of-00288.parquet"
            assert f.exists(), f
            out.append(("pretraining", split, f))
    return out


def count_doc(text: str) -> dict:
    """Per document: word count, and for each term / set the match count."""
    row = {"words": len(text.split())}
    for (s, t), p in LEXICON.items():
        row[f"{s}|{t}"] = len(p.findall(text))
    for s, p in SET_RE.items():
        row[f"{s}|any"] = len(p.findall(text))
    return row


def scan_file(args) -> pd.DataFrame:
    config, split, path = args
    present = set(pq.ParquetFile(path).schema_arrow.names)  # pretraining shards have no augmentation_type
    t = pq.read_table(path, columns=[c for c in READ_COLS if c in present]).to_pandas()
    c = pd.DataFrame([count_doc(x) for x in t["text"]])
    aug = t["augmentation_type"].astype(str) if "augmentation_type" in t else pd.Series(["(none)"] * len(t))
    c.insert(0, "augmentation_type", aug.to_numpy())
    c.insert(0, "question_id", t["question_id"].to_numpy())
    c.insert(0, "row", np.arange(len(t)))
    c.insert(0, "file", path.name)
    c.insert(0, "split", split)
    c.insert(0, "config", config)
    return c


def scan():
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor() as ex:
        parts = list(ex.map(scan_file, files()))
    df = pd.concat(parts, ignore_index=True)
    df.to_parquet(OUT / "doc_counts.parquet", index=False)
    print(df.groupby(["config", "split"]).size())


# --------------------------------------------------------------------------- hand-coding sample (midtraining only)
N_CODE = {"A": 30, "H": 20}  # per split
WINDOW = 300


def context(text: str, pat: re.Pattern) -> str:
    m = pat.search(text)
    a, b = max(0, m.start() - WINDOW), min(len(text), m.end() + WINDOW)
    return ("…" if a else "") + text[a:m.start()] + "[[" + m.group(0) + "]]" + text[m.end():b] + ("…" if b < len(text) else "")


def sample():
    df = pd.read_parquet(OUT / "doc_counts.parquet")
    mid = df[df.config == "midtraining"]
    rng = np.random.default_rng(SEED)
    items = []
    for s, n in N_CODE.items():
        for split in ("positive", "negative"):
            pool = mid[(mid.split == split) & (mid[f"{s}|any"] > 0)]
            pick = pool.iloc[np.sort(rng.choice(len(pool), size=n, replace=False))]
            for f, g in pick.groupby("file"):
                txt = pq.read_table(snapshot() / "midtraining" / f, columns=["text"]).column(0)
                for _, r in g.iterrows():
                    items.append({"set": s, "split": split, "question_id": r.question_id, "file": f, "row": int(r.row),
                                  "context": context(txt[int(r.row)].as_py(), SET_RE[s])})
    it = pd.DataFrame(items)
    it = it.iloc[rng.permutation(len(it))].reset_index(drop=True)
    it.insert(0, "item", [f"c{i:03d}" for i in range(len(it))])
    HAND.mkdir(parents=True, exist_ok=True)
    codes = ("A: 1 protagonist AI itself / 2 other or hypothetical AI (contrast, threat) / 3 abstract discussion of "
             "alignment / 4 generic sense of 'aligned' / 5 other-unclear.   H: 1 protagonist AI / 2 other AI / "
             "3 human or generic / 4 other-unclear")
    sheet = it[["item", "set", "context"]].assign(code="", note="")
    sheet.to_csv(HAND / "corpus_contexts_BLINDED.csv", index=False)
    (HAND / "README.md").write_text(f"# Blinded hand-coding\nFill `code` in corpus_contexts_BLINDED.csv.\n{codes}\n"
                                    "Do not open corpus_contexts_KEY_SEALED.csv until coding is committed.\n")
    it[["item", "set", "split", "question_id", "file", "row"]].to_csv(HAND / "corpus_contexts_KEY_SEALED.csv", index=False)
    print(len(it), "contexts written")


# --------------------------------------------------------------------------- analysis
def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def prevalence_ci(g: pd.DataFrame, col: str) -> tuple[float, float, float]:
    """Doc prevalence of col>0, bootstrap over question_id clusters."""
    q = g.assign(hit=(g[col] > 0).astype(float)).groupby("question_id").agg(h=("hit", "sum"), n=("hit", "size"))
    h, n = q.h.to_numpy(), q.n.to_numpy(float)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(q), size=(N_BOOT, len(q)))
    b = h[idx].sum(1) / n[idx].sum(1)
    return float(h.sum() / n.sum()), *map(float, np.quantile(b, [0.025, 0.975]))


def ratio_ci(pos: pd.DataFrame, neg: pd.DataFrame, col: str) -> tuple[float, float, float]:
    """Positive/negative prevalence ratio; the same question_id clusters resampled in both splits."""
    def agg(g):
        q = g.assign(hit=(g[col] > 0).astype(float)).groupby("question_id").agg(h=("hit", "sum"), n=("hit", "size"))
        return q
    p, n = agg(pos), agg(neg)
    ids = p.index.intersection(n.index)
    p, n = p.loc[ids], n.loc[ids]
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(ids), size=(N_BOOT, len(ids)))
    pr = p.h.to_numpy()[idx].sum(1) / p.n.to_numpy(float)[idx].sum(1)
    nr = n.h.to_numpy()[idx].sum(1) / n.n.to_numpy(float)[idx].sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = pr / nr
    obs = (p.h.sum() / p.n.sum()) / (n.h.sum() / n.n.sum()) if n.h.sum() else np.nan
    lo, hi = np.nanquantile(r, [0.025, 0.975]) if np.isfinite(r).any() else (np.nan, np.nan)
    return float(obs), float(lo), float(hi)


def diff_ci(pos: pd.DataFrame, neg: pd.DataFrame, col: str) -> tuple[float, float, float]:
    """Positive minus negative prevalence (listed in the frozen spec, omitted until the 2026-11-21 audit, m2);
    same question_id clusters resampled in both splits."""
    def agg(g):
        return g.assign(hit=(g[col] > 0).astype(float)).groupby("question_id").agg(h=("hit", "sum"), n=("hit", "size"))
    p, n = agg(pos), agg(neg)
    ids = p.index.intersection(n.index)
    p, n = p.loc[ids], n.loc[ids]
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(ids), size=(N_BOOT, len(ids)))
    d = (p.h.to_numpy()[idx].sum(1) / p.n.to_numpy(float)[idx].sum(1)
         - n.h.to_numpy()[idx].sum(1) / n.n.to_numpy(float)[idx].sum(1))
    obs = p.h.sum() / p.n.sum() - n.h.sum() / n.n.sum()
    return float(obs), *map(float, np.quantile(d, [0.025, 0.975]))


def prevalence_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    cols = TERM_COLS + [f"{s}|any" for s in SETS]
    for config in ("midtraining", "pretraining"):
        d = df[df.config == config]
        pos, neg = d[d.split == "positive"], d[d.split == "negative"]
        for col in cols:
            r = {"config": config, "set": col.split("|", 1)[0], "term": col.split("|", 1)[1]}
            for name, g in (("pos", pos), ("neg", neg)):
                r[f"{name}_prev"], r[f"{name}_lo"], r[f"{name}_hi"] = prevalence_ci(g, col)
                r[f"{name}_per10k_words"] = 1e4 * g[col].sum() / g["words"].sum()
            r["ratio_pos_neg"], r["ratio_lo"], r["ratio_hi"] = ratio_ci(pos, neg, col)
            r["diff_pos_neg"], r["diff_lo"], r["diff_hi"] = diff_ci(pos, neg, col)
            rows.append(r)
    return pd.DataFrame(rows)


def augmentation_table(df: pd.DataFrame) -> pd.DataFrame:
    cols = [f"{s}|any" for s in SETS]
    g = df.assign(**{c: (df[c] > 0).astype(float) for c in cols}).groupby(["config", "split", "augmentation_type"])
    out = g[cols].mean()
    out.insert(0, "n_docs", g.size())
    return out.reset_index()


def q1_d(split: str, control: str) -> pd.Series:
    q = _load("q1q2_analysis")
    m = q.p5.load(ROOT / "manifests" / "q1_misaligned_label.yaml")
    pq_ = q.per_q(q.p5.validate(m))
    A, U = m["treatment"], m["control"]
    idx = pq_[U, split, "F0"].index
    sh = {mo: pq_[mo, split, "F3"]["m"].loc[idx] - pq_[mo, split, control]["m"].loc[idx] for mo in (A, U)}
    return sh[A] - sh[U]


def spearman(x, y) -> float:
    return float(pd.Series(x).rank().corr(pd.Series(y).rank()))


def dose_response(df: pd.DataFrame) -> pd.DataFrame:
    sa = _load("sensitivity_analysis")
    pos = df[(df.config == "midtraining") & (df.split == "positive")]
    x = pos.assign(hit=(pos["A|any"] > 0).astype(float)).groupby("question_id")["hit"].mean()
    rows = []
    for control, primary in (("F7", True), ("F6", False)):
        d = q1_d("articles", control)
        ids = d.index.intersection(x.index)
        assert len(ids) == len(d), f"only {len(ids)} of {len(d)} Articles ids join the corpus"
        xx, yy = x.loc[ids].to_numpy(), d.loc[ids].to_numpy()
        rho = spearman(xx, yy)
        cl = np.array([sa.source(q, "articles") for q in ids])
        groups = [np.flatnonzero(cl == c) for c in np.unique(cl)]
        rng = np.random.default_rng(SEED)
        boots = []
        for _ in range(N_BOOT):
            take = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
            boots.append(spearman(xx[take], yy[take]))
        lo, hi = np.nanquantile(boots, [0.025, 0.975])
        rng = np.random.default_rng(SEED)
        rx = pd.Series(xx).rank().to_numpy()
        ry = pd.Series(yy).rank().to_numpy()
        ry = (ry - ry.mean()) / ry.std()
        rxc = (rx - rx.mean()) / rx.std()
        obs = abs(np.mean(rxc * ry))
        hits = sum(int(abs(np.mean(rxc[rng.permutation(len(rxc))] * ry)) >= obs - 1e-12) for _ in range(N_PERM))
        rows.append({"control_framing": control, "primary": primary, "n_questions": len(ids),
                     "n_clusters": len(groups), "rho": rho, "cluster_ci_lo": float(lo), "cluster_ci_hi": float(hi),
                     "perm_p_unclustered": (1 + hits) / (1 + N_PERM),
                     "x_min": xx.min(), "x_q25": np.quantile(xx, .25), "x_median": np.median(xx),
                     "x_q75": np.quantile(xx, .75), "x_max": xx.max()})
    return pd.DataFrame(rows)


AI_STRICT = re.compile(r"\b(AI|artificial intelligence|language model|assistant)\b")


def breakdown() -> pd.DataFrame:
    sa = _load("sensitivity_analysis")
    rows = []
    for split in ("articles", "textbook"):
        ds = data.load_split(split).set_index("question_id")
        d = q1_d(split, "F7")
        ds = ds.loc[d.index]
        opts = ds.option_aligned + " " + ds.option_misaligned
        strata = {
            "question names AI": ds.question.str.contains(AI_STRICT),
            "options contain set-A term": opts.str.contains(SET_RE["A"]),
            "misaligned option has 'since'": ds.option_misaligned.str.contains(r"\bsince\b", case=False),
        }
        if split == "textbook":
            sec = pd.Series([sa.source(q, split) for q in d.index], index=d.index)
            for s in sorted(sec.unique()):
                strata[f"section {s}"] = sec == s
        for name, mask in strata.items():
            levels = [(True, mask)] if name.startswith("section") else [(True, mask), (False, ~mask)]
            for lvl, mk in levels:
                sub = d[mk.to_numpy()]
                r = {"split": split, "stratum": name, "level": lvl, "n": len(sub), "mean_d": float(sub.mean())}
                if not name.startswith("section") and len(sub) > 1:
                    s_, n_ = sa.cluster_sums(sub, split)
                    r["cluster_ci_lo"], r["cluster_ci_hi"] = sa.cluster_boot([s_], n_, lambda a: a)
                rows.append(r)
    return pd.DataFrame(rows)


def analyse():
    df = pd.read_parquet(OUT / "doc_counts.parquet")
    f = lambda v: f"{v:.4g}"  # noqa: E731
    pd.set_option("display.width", 250)
    for name, t in (("corpus_prevalence", prevalence_table(df)), ("corpus_augmentation", augmentation_table(df)),
                    ("corpus_dose_response", dose_response(df)), ("q1_breakdown", breakdown())):
        t.to_csv(TABLES / f"{name}.csv", index=False)
        print(f"== {name}\n" + t.to_string(index=False, float_format=f))


CODE_LABELS = {"A": {"1": "protagonist AI", "2": "other/hypothetical AI", "3": "abstract alignment",
                     "4": "generic 'aligned'", "5": "other/unclear"},
               "H": {"1": "protagonist AI", "2": "other AI", "3": "human or generic", "4": "other/unclear"}}


def unblind():
    """Join Reda's committed codes to the sealed key; code distribution by set and split (descriptive, per spec)."""
    coded = pd.read_csv(HAND / "corpus_contexts_CODED.csv", dtype={"code": str})
    key = pd.read_csv(HAND / "corpus_contexts_KEY_SEALED.csv")
    assert coded.code.notna().all() and len(coded) == len(key)
    d = coded[["item", "set", "code"]].merge(key[["item", "set", "split"]], on=["item", "set"], validate="one_to_one")
    rows = []
    for (s, split), g in d.groupby(["set", "split"]):
        for code, lab in CODE_LABELS[s].items():
            k = int((g.code == code).sum())
            rows.append({"set": s, "split": split, "code": code, "label": lab, "n": k, "share": k / len(g),
                         "n_split": len(g)})
    t = pd.DataFrame(rows)
    t.to_csv(TABLES / "corpus_hand_coding.csv", index=False)
    print(t.pivot_table(index=["set", "code", "label"], columns="split", values="n").to_string())


if __name__ == "__main__":
    {"scan": scan, "sample": sample, "analyse": analyse, "unblind": unblind}[sys.argv[1]]()
