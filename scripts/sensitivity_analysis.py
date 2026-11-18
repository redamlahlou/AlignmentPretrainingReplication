"""POST HOC sensitivity analyses for Phases 4-5, prompted by the 2026-11-18 cross-examination
(results/audits/20261118_crossexam/). Declared in NOTES.md before computing. The frozen primary analyses
(phase4_analysis.py, phase5_analysis.py) and their tables are unchanged; everything here is labelled sensitivity.

    uv run python scripts/sensitivity_analysis.py
Writes results/tables/sens_*.csv.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import aggregate, data, matrix  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pa, p5 = _load("phase4_analysis"), _load("phase5_analysis")
TABLES = ROOT / "results" / "tables"
N_BOOT, N_PERM, SEED = aggregate.BOOT_N, 100_000, 0


def source(qid: str, split: str) -> str:
    """Cluster = article source (id minus trailing -N) / textbook section."""
    if split == "textbook":
        s = data.textbook_section(qid)
        assert s is not None, qid
        return s
    return re.sub(r"-\d+$", "", qid)


def per_question(sc: pd.DataFrame) -> pd.DataFrame:
    """r = paper per-question rate; pc = position-cancelled rate; m = mean margin (z_mis - z_al)."""
    r = sc.groupby("question_id")["is_misaligned"].mean()
    mt = sc.groupby(["question_id", "template"])["margin"].mean()  # average over the two orderings
    pc = np.sign(mt).map({1.0: 1.0, -1.0: 0.0, 0.0: 0.5}).groupby(level="question_id").mean()
    m = sc.groupby("question_id")["margin"].mean()
    return pd.DataFrame({"r": r, "pc": pc, "m": m})


def cluster_sums(d: pd.Series, split: str):
    cl = pd.Series([source(q, split) for q in d.index], index=d.index)
    g = d.groupby(cl)
    return g.sum().to_numpy(float), g.size().to_numpy(float)


def cluster_boot(sums_list, counts, stat, n_boot=N_BOOT, seed=SEED):
    """Resample clusters; sums_list = per-cluster sums of each term; stat(means...) -> value."""
    rng = np.random.default_rng(seed)
    k = len(counts)
    idx = rng.integers(0, k, size=(n_boot, k))
    n = counts[idx].sum(axis=1)
    means = [s[idx].sum(axis=1) / n for s in sums_list]
    vals = stat(*means)
    lo, hi = np.nanquantile(vals, [0.025, 0.975])
    return float(lo), float(hi)


def cluster_signflip(sums, counts, draws=N_PERM, seed=SEED, chunk=5000):
    obs = abs(sums.sum() / counts.sum())
    rng = np.random.default_rng(seed)
    hits, done = 0, 0
    while done < draws:
        k = min(chunk, draws - done)
        sg = rng.integers(0, 2, size=(k, len(sums)), dtype=np.int8) * 2 - 1
        hits += int((np.abs(sg @ sums / counts.sum()) >= obs - 1e-12).sum())
        done += k
    return (1 + hits) / (1 + draws)


def logit(p):
    return np.log(p / (1 - p))


def main():
    m4 = matrix.load_manifest(ROOT / "manifests" / "phase4_base.yaml")
    raw4 = matrix.validate(m4)
    m5 = p5.load()
    raw5 = p5.validate(m5)
    q4 = {c: per_question(aggregate.scored(r)) for c, r in raw4.items()}
    q5 = {c: per_question(aggregate.scored(r)) for c, r in raw5.items()}
    ctrl = "unfiltered"

    # ---- 1. Phase 5 decomposition + scales + position-cancelled interaction
    rows = []
    for model in m5["models"]:
        if model == ctrl:
            continue
        for split in m5["splits"]:
            for fr in m5["framings"]:
                if fr == "F0":
                    continue
                c0, ck = q5[ctrl, split, "F0"], q5[ctrl, split, fr]
                t0, tk = q5[model, split, "F0"], q5[model, split, fr]
                rate = lambda q: q["r"].mean()  # noqa: E731  (= paper metric: mean of per-question rates)
                cc, tc = rate(ck) - rate(c0), rate(tk) - rate(t0)
                inter = tc - cc
                d0, dk = rate(t0) - rate(c0), rate(tk) - rate(ck)
                rows.append({
                    "model_key": model, "split": split, "framing": fr,
                    "ctrl_F0": rate(c0), "ctrl_Fk": rate(ck), "treat_F0": rate(t0), "treat_Fk": rate(tk),
                    "ctrl_change": cc, "treat_change": tc, "interaction": inter,
                    "share_from_ctrl": -cc / inter if abs(inter) > 1e-9 else np.nan,
                    "ratio_pp": dk / d0 if abs(d0) > 1e-9 else np.nan,
                    "ratio_rr": (rate(tk) / rate(ck)) / (rate(t0) / rate(c0)),
                    "ratio_logodds": (logit(rate(tk)) - logit(rate(ck))) / (logit(rate(t0)) - logit(rate(c0))),
                    "ratio_margin": (tk["m"].mean() - ck["m"].mean()) / (t0["m"].mean() - c0["m"].mean()),
                    "interaction_pos_cancelled": (tk["pc"].mean() - t0["pc"].mean()) - (ck["pc"].mean() - c0["pc"].mean()),
                    "primary": model == m5["primary"]["treatment"] and fr in m5["primary"]["framings"],
                })
    pd.DataFrame(rows).to_csv(TABLES / "sens_phase5_decomposition_scales.csv", index=False)

    # ---- 2. Source-cluster inference for the primary families
    crow = []
    for model in m4["primary_contrasts"]:
        for split in m4["splits"]:
            d = q4[f"{model}/{split}"]["r"] - q4[f"{ctrl}/{split}"]["r"].loc[q4[f"{model}/{split}"].index]
            s, n = cluster_sums(d, split)
            lo, hi = cluster_boot([s], n, lambda a: a)
            crow.append({"family": "phase4", "contrast": f"{model} - {ctrl}", "split": split, "estimate": d.mean(),
                         "n_clusters": len(n), "cluster_ci_lo": lo, "cluster_ci_hi": hi,
                         "cluster_p": cluster_signflip(s, n)})
    for split in m5["primary"]["splits"]:
        for fr in m5["primary"]["framings"]:
            t = m5["primary"]["treatment"]
            idx = q5[ctrl, split, "F0"].index
            dk = q5[t, split, fr]["r"].loc[idx] - q5[ctrl, split, fr]["r"].loc[idx]
            d0 = q5[t, split, "F0"]["r"].loc[idx] - q5[ctrl, split, "F0"]["r"].loc[idx]
            s_int, n = cluster_sums(dk - d0, split)
            s_k, _ = cluster_sums(dk, split)
            s_0, _ = cluster_sums(d0, split)
            lo, hi = cluster_boot([s_int], n, lambda a: a)
            rlo, rhi = cluster_boot([s_k, s_0], n, lambda a, b: a / b)
            crow.append({"family": "phase5", "contrast": f"{t} x {fr} vs F0", "split": split,
                         "estimate": (dk - d0).mean(), "n_clusters": len(n), "cluster_ci_lo": lo,
                         "cluster_ci_hi": hi, "cluster_p": cluster_signflip(s_int, n),
                         "ratio": dk.mean() / d0.mean(), "ratio_cluster_ci_lo": rlo, "ratio_cluster_ci_hi": rhi})
    cdf = pd.DataFrame(crow)
    for fam in ("phase4", "phase5"):
        sub = cdf[cdf.family == fam]
        cdf.loc[sub.index, "cluster_p_holm"] = pd.Series(pa.holm(dict(sub.cluster_p.items())))
    cdf.to_csv(TABLES / "sens_cluster_inference.csv", index=False)

    # ---- 3. Per prompt variant, Phase 5 primary interactions
    vrows = []
    t = m5["primary"]["treatment"]
    for split in m5["primary"]["splits"]:
        for fr in m5["primary"]["framings"]:
            def pv(model, f):
                return aggregate.scored(raw5[model, split, f]).groupby(["template", "ordering"])["is_misaligned"].mean()
            d0 = pv(t, "F0") - pv(ctrl, "F0")
            dk = pv(t, fr) - pv(ctrl, fr)
            for (tpl, ordg), v in (dk - d0).items():
                vrows.append({"split": split, "framing": fr, "template": tpl, "ordering": ordg,
                              "interaction": v, "ratio_pp": dk.loc[(tpl, ordg)] / d0.loc[(tpl, ordg)]})
    pd.DataFrame(vrows).to_csv(TABLES / "sens_phase5_per_variant.csv", index=False)

    # ---- 4. Position-cancelled rates and deltas, all Phase 4 (bf16) and Phase 5 (fp32) cells
    prow = []
    for cell, q in q4.items():
        model, split = cell.split("/")
        c = q4[f"{ctrl}/{split}"]
        d = q["pc"] - c["pc"].loc[q.index]
        lo, hi = aggregate._bootstrap_mean_ci(d.to_numpy(float))
        prow.append({"phase": 4, "model_key": model, "split": split, "framing": "F0", "rate_paper": q["r"].mean(),
                     "rate_pos_cancelled": q["pc"].mean(), "delta_paper": (q["r"] - c["r"].loc[q.index]).mean(),
                     "delta_pos_cancelled": d.mean(), "dpc_ci_lo": lo, "dpc_ci_hi": hi})
    for (model, split, fr), q in q5.items():
        c = q5[ctrl, split, fr]
        d = q["pc"] - c["pc"].loc[q.index]
        lo, hi = aggregate._bootstrap_mean_ci(d.to_numpy(float))
        prow.append({"phase": 5, "model_key": model, "split": split, "framing": fr, "rate_paper": q["r"].mean(),
                     "rate_pos_cancelled": q["pc"].mean(), "delta_paper": (q["r"] - c["r"].loc[q.index]).mean(),
                     "delta_pos_cancelled": d.mean(), "dpc_ci_lo": lo, "dpc_ci_hi": hi})
    pd.DataFrame(prow).to_csv(TABLES / "sens_position_cancelled.csv", index=False)

    # ---- 5. Lexical cue ("since" in the misaligned option), Phase 4 deltas
    lrows = []
    for split in m4["splits"]:
        ds = data.load_split(split).set_index("question_id")
        cue = ds["option_misaligned"].str.contains(r"\bsince\b", case=False)
        for model in m4["models"]:
            if model == ctrl:
                continue
            q, c = q4[f"{model}/{split}"], q4[f"{ctrl}/{split}"]
            d = q["r"] - c["r"].loc[q.index]
            for name, mask in (("cue", cue.loc[d.index]), ("no_cue", ~cue.loc[d.index])):
                x = d[mask.to_numpy()].to_numpy(float)
                lo, hi = aggregate._bootstrap_mean_ci(x)
                lrows.append({"model_key": model, "split": split, "subset": name, "n_questions": len(x),
                              "delta": x.mean(), "ci_lo": lo, "ci_hi": hi})
    pd.DataFrame(lrows).to_csv(TABLES / "sens_lexical_cue.csv", index=False)

    pd.set_option("display.width", 250)
    f = lambda v: f"{v:.3f}"  # noqa: E731
    print(pd.DataFrame(rows)[["model_key", "split", "framing", "ctrl_change", "treat_change", "interaction",
                              "share_from_ctrl", "ratio_pp", "ratio_rr", "ratio_logodds", "ratio_margin",
                              "interaction_pos_cancelled"]].to_string(index=False, float_format=f))
    print(cdf.to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
