"""EXPLORATORY: Phase 4 effects split by how much the options' wording gives away the misaligned one.
Spec and reading rule: manifests/giveaway_strata.yaml (frozen before any effect was split by the score).

    uv run --with scikit-learn==1.10.0 python scripts/giveaway_strata.py
Writes results/tables/giveaway_strata_{levels,effects,weak_vs_strong}.csv.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parent.parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


oo = _load("options_only_classifier")
sa = oo.sa
SCALES = ["m", "r", "pc", "r_fp32"]


def held_out_score(df, words: str, m_oo: dict) -> pd.Series:
    """Signed held-out score per question, comparable across folds (each fold divided by its training RMS)."""
    if words == "style_words":  # function words + "since": the no_since filter is applied by feature set, so add it here
        words, m_oo = "all_words", m_oo | {"only": m_oo["function_words"] | {"since"}}
    if "only" in m_oo:
        keep = lambda s: " ".join(w for w in oo.tokens(s) if w in m_oo["only"])  # noqa: E731
        df = df.assign(option_misaligned=df.option_misaligned.map(keep), option_aligned=df.option_aligned.map(keep))
    out = pd.Series(np.nan, index=df.index)
    for k, (tr, te) in enumerate(oo.GroupKFold(m_oo["outer_folds"]).split(df, groups=df.group)):
        f, w, _ = oo.train(df.iloc[tr], words, m_oo, m_oo["seed"] + k)
        out.iloc[te] = (f.diff(df.iloc[te]) @ w) / np.sqrt(np.mean((f.diff(df.iloc[tr]) @ w) ** 2))
    assert out.notna().all()
    return out


def bins(score: pd.Series, n: int) -> pd.Series:
    """Equal-count bins, 1 = weakest giveaway; ties broken by row order."""
    return pd.qcut(score.rank(method="first"), n, labels=range(1, n + 1)).astype(int)


def boot_diff(d: pd.Series, weak: pd.Series, strong: pd.Series, group: pd.Series, seed: int, n_boot=10_000):
    """mean(d | weak) - mean(d | strong), whole sources resampled. Returns estimate, 95% and 99.17% CIs."""
    t = pd.DataFrame({"a": d * weak, "na": weak * 1.0, "b": d * strong, "nb": strong * 1.0}).groupby(group).sum().to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(t), size=(n_boot, len(t)))
    s = t[idx].sum(axis=1)
    v = s[:, 0] / s[:, 1] - s[:, 2] / s[:, 3]
    q = np.nanquantile(v, [0.025, 0.975, 0.05 / 12, 1 - 0.05 / 12])
    return d[weak].mean() - d[strong].mean(), *map(float, q)


def read_weak(p_holm, est: dict, overall_r: float) -> str:
    if p_holm >= 0.05:
        return "no clear effect"
    same = {np.sign(v) for v in est.values()} == {np.sign(overall_r)}
    return "holds" if same else "scale- or precision-dependent"


def read_diff(lo, hi, est: dict) -> str:
    if lo <= 0 <= hi:
        return "no clear effect"
    return "varies with wording" if len({np.sign(v) for v in est.values()}) == 1 else "scale- or precision-dependent"


def outcomes(man) -> dict:
    """(model, split) -> per-question m, r, pc (Phase 4, bf16) and r_fp32 where a run exists."""
    aggregate, matrix = sa.aggregate, sa.matrix
    e2e = _load("e2e_fp32_analysis")
    m4 = matrix.load_manifest(ROOT / "manifests" / "phase4_base.yaml")
    q = {tuple(c.split("/")): sa.per_question(aggregate.scored(r)) for c, r in matrix.validate(m4).items()}
    raw5 = sa.p5.validate(sa.p5.load())
    for (model, split), t in q.items():
        if (model, split) in e2e.FP32_RUNS:
            raw = pd.read_parquet(aggregate.RAW_DIR / f"{e2e.fp32_run(model, split)}.parquet")
        elif (model, split, "F0") in raw5:
            raw = raw5[model, split, "F0"]
        else:
            t["r_fp32"] = np.nan
            continue
        aggregate.check_reportable(raw)
        assert aggregate._single(raw, "lm_head", model) == "fp32"
        t["r_fp32"] = sa.per_question(aggregate.scored(raw))["r"]
        assert t.r_fp32.notna().all()
    return q


def main():
    man, m_oo, df = yaml.safe_load((ROOT / "manifests" / "giveaway_strata.yaml").read_text()), oo.load_manifest(), oo.load()
    df = df.set_index("question_id", drop=False)
    assert df.index.is_unique
    q, ctrl = outcomes(man), man["control"]
    cells = [(a, s) for a in man["analyses"] for s in man["splits"]]
    scores = dict(zip(cells, Parallel(n_jobs=oo.N_JOBS)(
        delayed(held_out_score)(df[df.split == s], man["analyses"][a]["words"], m_oo) for a, s in cells)))
    levels, effects, diffs = [], [], []
    for (a, split), sc in scores.items():
        cfg = man["analyses"][a]
        if cfg["questions"] == "neither_since":
            sc = sc[df.neither_since.loc[sc.index]]
        b, g, last = bins(sc, cfg["bins"]), df.group.loc[sc.index], cfg["bins"]
        for (model, sp), t in q.items():
            if sp != split:
                continue
            t, c = t.loc[sc.index], q[ctrl, split].loc[sc.index]
            for k in range(1, last + 1):
                x = b == k
                levels.append({"analysis": a, "split": split, "bin": k, "n_questions": int(x.sum()),
                               "wording_accuracy": float(oo.correct(sc[x].to_numpy()).mean()), "model_key": model,
                               **{s: t[s][x].mean() for s in SCALES}})
            if model == ctrl:
                continue
            d, base = t[SCALES] - c[SCALES], {"analysis": a, "split": split, "model_key": model,
                                               "primary": model in man["primary_contrasts"]}
            for k in range(1, last + 1):
                x = b == k
                row = base | {"bin": k, "n_questions": int(x.sum())}
                gs = d[x].groupby(g[x])
                n = gs.size().to_numpy(float)
                for s in SCALES:
                    row[f"est_{s}"] = d[s][x].mean()
                    row[f"ci_lo_{s}"], row[f"ci_hi_{s}"] = sa.cluster_boot([gs[s].sum().to_numpy(float)], n, lambda v: v)
                rt, rc = t.r[x].mean(), c.r[x].mean()
                row["est_logodds"] = sa.logit(rt) - sa.logit(rc) if 0 < rt < 1 else np.nan
                row["overall_r"] = d.r.mean()
                if k == 1 and row["primary"]:
                    row["cluster_p"] = sa.cluster_signflip(gs["m"].sum().to_numpy(float), n)
                effects.append(row)
            row = dict(base)
            for s in SCALES:
                if d[s].notna().all():
                    r = boot_diff(d[s], b == 1, b == last, g, man["seed"])
                    row |= dict(zip([f"{p}_{s}" for p in ("est", "ci_lo", "ci_hi", "ci99_lo", "ci99_hi")], r))
            if row["primary"]:
                row["reading"] = read_diff(row["ci99_lo_m"], row["ci99_hi_m"], {s: row[f"est_{s}"] for s in SCALES})
            diffs.append(row)
    e = pd.DataFrame(effects)
    for a in man["analyses"]:
        p = e[(e.analysis == a) & e.cluster_p.notna()].cluster_p
        assert len(p) == 6
        e.loc[p.index, "p_holm"] = pd.Series(sa.pa.holm(dict(p.items())))
    for i in e.index[e.p_holm.notna()]:
        e.loc[i, "reading"] = read_weak(e.p_holm[i], {s: e[f"est_{s}"][i] for s in SCALES}, e.overall_r[i])
    pd.DataFrame(levels).to_csv(oo.TABLES / "giveaway_strata_levels.csv", index=False)
    e.to_csv(oo.TABLES / "giveaway_strata_effects.csv", index=False)
    pd.DataFrame(diffs).to_csv(oo.TABLES / "giveaway_strata_weak_vs_strong.csv", index=False)


if __name__ == "__main__":
    main()
