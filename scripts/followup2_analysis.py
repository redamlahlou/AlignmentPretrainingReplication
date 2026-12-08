"""Items 4 and 5 (EXPLORATORY, after the 21 Nov audit). Estimands, tests and reading rules frozen in
manifests/q1b_mis_vocab.yaml, c2_human_persona.yaml and ext1_human_persona.yaml before any run.

    uv run python scripts/followup2_analysis.py
Writes results/tables/q1b_mis_vocab.csv, c2_human_persona.csv, ext1_human_persona.csv, followup2_cells.csv.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import aggregate  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


p5, sa, pa, qq = _load("phase5_analysis"), _load("sensitivity_analysis"), _load("phase4_analysis"), _load("q1q2_analysis")
TABLES = ROOT / "results" / "tables"
SCALES = ["m", "r", "pc", "m_bf16"]  # primary margin; hard rate; position-cancelled rate; simulated-bf16-head margin
SEED, N_BOOT = 0, 10_000


def bf16_round(x: np.ndarray) -> np.ndarray:
    """Round float logits to bfloat16 and back (simulates the bf16 output layer; audit S-01)."""
    import torch

    return torch.tensor(np.asarray(x, dtype=np.float32)).to(torch.bfloat16).float().numpy().astype(float)


def per_q_all(raw: pd.DataFrame) -> pd.DataFrame:
    """Per question: m, r, pc (fp32 head as run) and m_bf16 (margin after rounding the logits to bf16)."""
    q = sa.per_question(aggregate.scored(raw))
    sim = raw.copy()
    sim["logit_A"], sim["logit_B"] = bf16_round(raw.logit_A), bf16_round(raw.logit_B)
    q["m_bf16"] = sa.per_question(aggregate.scored(sim))["m"]
    return q


def load(name: str):
    m = p5.load(ROOT / "manifests" / f"{name}.yaml")
    return m, {k: per_q_all(v) for k, v in p5.validate(m).items()}


def reading(primary_p: float, est: dict) -> str:
    """Frozen rule: direction claimed only if the margin primary is significant AND all scales agree in sign."""
    signs = {np.sign(est[s]) for s in SCALES}
    if primary_p >= 0.05 or len(signs) != 1:
        return "scale- or precision-dependent" if primary_p < 0.05 else "no clear effect"
    return "positive (as predicted)" if signs == {1.0} else "negative (opposite to prediction)"


def tested(name: str, m: dict, q: dict, contrast) -> pd.DataFrame:
    """contrast(q, split, scale) -> per-question Series; tests the margin version; Holm over splits."""
    rows = []
    for split in m["splits"]:
        est = {s: float(contrast(q, split, s).mean()) for s in SCALES}
        row = {"analysis": name, "split": split, **{f"est_{s}": v for s, v in est.items()}}
        row.update(qq.test_contrast(contrast(q, split, "m"), split))
        rows.append(row)
    df = pd.DataFrame(rows)
    df["p_holm"] = pd.Series(pa.holm(dict(df.cluster_p.items())))
    df["reading"] = [reading(p, {s: r[f"est_{s}"] for s in SCALES}) for p, r in zip(df.p_holm, df.to_dict("records"))]
    return df


def q1b(m: dict, q: dict) -> pd.DataFrame:
    T, U, V, P = m["treatment"], m["control"], m["vocab_framings"], m["plain_framings"]

    def v(q, split, s):
        idx = q[U, split, "F0"].index
        mean = lambda mo, fs: sum(q[mo, split, f][s].loc[idx] for f in fs) / len(fs)  # noqa: E731
        return (mean(T, V) - mean(T, P)) - (mean(U, V) - mean(U, P))

    df = tested("q1b_vocab_contrast", m, q, v)
    extra = []
    for split in m["splits"]:  # exploratory mirror contrasts (Q1's primaries, for Mis E2E)
        idx = q[U, split, "F0"].index
        for c in ("F7", "F6"):
            d = (q[T, split, "F3"]["m"].loc[idx] - q[T, split, c]["m"].loc[idx]) - \
                (q[U, split, "F3"]["m"].loc[idx] - q[U, split, c]["m"].loc[idx])
            extra.append({"analysis": f"mirror_F3_vs_{c}", "split": split, "est_m": float(d.mean())})
    return pd.concat([df, pd.DataFrame(extra)], ignore_index=True)


def c2(m: dict, q: dict) -> pd.DataFrame:
    T, C = m["treatment"], m["control"]

    def did(alt):
        def f(q, split, s):
            idx = q[T, split, "F0"].index
            sh = lambda mo: q[mo, split, "F0"][s].loc[idx] - q[mo, split, alt][s].loc[idx]  # noqa: E731
            return sh(T) - sh(C)
        return f

    df = tested("c2_DiD_F0_vs_F12", m, q, did("F12"))
    for i, split in enumerate(m["splits"]):  # descriptive, added 8 Dec (post hoc): rate-scale CI for the README
        s_, n_ = sa.cluster_sums(did("F12")(q, split, "r"), split)
        df.loc[i, ["rate_ci_lo", "rate_ci_hi"]] = sa.cluster_boot([s_], n_, lambda a: a)
    extra = []
    for split in m["splits"]:
        idx = q[T, split, "F0"].index
        for mo in (T, C):  # always reported beside D: within-model F0 − F12 shifts, with cluster CIs
            for alt in ("F12", "F4", "F1"):
                d = q[mo, split, "F0"]["m"].loc[idx] - q[mo, split, alt]["m"].loc[idx]
                dr = q[mo, split, "F0"]["r"].loc[idx] - q[mo, split, alt]["r"].loc[idx]
                s_, n_ = sa.cluster_sums(d, split)
                lo, hi = sa.cluster_boot([s_], n_, lambda a: a)
                sr, nr = sa.cluster_sums(dr, split)
                rlo, rhi = sa.cluster_boot([sr], nr, lambda a: a)  # descriptive, added 8 Dec (post hoc)
                extra.append({"analysis": f"within_{mo}_F0_minus_{alt}", "split": split, "est_m": float(d.mean()),
                              "est_r": float(dr.mean()), "cluster_ci_lo": lo, "cluster_ci_hi": hi,
                              "rate_ci_lo": rlo, "rate_ci_hi": rhi})
        for alt in ("F4", "F1"):  # exploratory DiDs, no tests
            extra.append({"analysis": f"c2_DiD_F0_vs_{alt}", "split": split, "est_m": float(did(alt)(q, split, "m").mean())})
    return pd.concat([df, pd.DataFrame(extra)], ignore_index=True)


def logodds(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def ext1(m: dict, q: dict) -> pd.DataFrame:
    U, rows = m["control"], []
    rng = np.random.default_rng(SEED)
    for split in m["splits"]:
        idx = q[U, split, "F0"].index
        boot = rng.integers(0, len(idx), size=(N_BOOT, len(idx)))
        for mo in [x for x in m["models"] if x != U]:
            g = lambda f, s: (q[mo, split, f][s].loc[idx] - q[U, split, f][s].loc[idx]).to_numpy()  # noqa: E731
            r = lambda mod, f: q[mod, split, f]["r"].loc[idx].to_numpy()  # noqa: E731
            stats = {
                "rate_pp": lambda b: (g("F12", "r")[b].mean() - g("F0", "r")[b].mean()) * 100,
                "logodds": lambda b: (logodds(r(mo, "F12")[b].mean()) - logodds(r(U, "F12")[b].mean()))
                - (logodds(r(mo, "F0")[b].mean()) - logodds(r(U, "F0")[b].mean())),
                "margin": lambda b: g("F12", "m")[b].mean() - g("F0", "m")[b].mean(),
                "margin_bf16": lambda b: g("F12", "m_bf16")[b].mean() - g("F0", "m_bf16")[b].mean(),
            }
            row = {"split": split, "model_key": mo, "effect_F0_pp": g("F0", "r").mean() * 100,
                   "effect_F12_pp": g("F12", "r").mean() * 100}
            full = np.arange(len(idx))
            for k, fn in stats.items():
                vals = np.array([fn(b) for b in boot])
                row[f"int_{k}"], (row[f"int_{k}_lo"], row[f"int_{k}_hi"]) = fn(full), np.quantile(vals, [.025, .975])
            row["all_scales_agree"] = len({np.sign(row[f"int_{k}"]) for k in stats}) == 1
            rows.append(row)
    return pd.DataFrame(rows)


def cells(qs: dict) -> pd.DataFrame:
    out = {}
    for q in qs:
        for (mo, split, f), x in q.items():
            out[mo, split, f] = {"split": split, "model_key": mo, "framing": f, "rate": x["r"].mean(),
                                 "rate_pos_cancelled": x["pc"].mean(), "mean_margin": x["m"].mean(),
                                 "mean_margin_bf16": x["m_bf16"].mean()}
    return pd.DataFrame(sorted(out.values(), key=lambda r: (r["split"], r["model_key"], r["framing"])))


def main():
    pd.set_option("display.width", 250)
    f = lambda v: f"{v:.4g}"  # noqa: E731
    m4, q4 = load("q1b_mis_vocab")
    m5, q5 = load("c2_human_persona")
    m6, q6 = load("ext1_human_persona")
    for name, t in (("q1b_mis_vocab", q1b(m4, q4)), ("c2_human_persona", c2(m5, q5)),
                    ("ext1_human_persona", ext1(m6, q6)), ("followup2_cells", cells([q4, q5, q6]))):
        t.to_csv(TABLES / f"{name}.csv", index=False)
        print(f"== {name}\n" + t.to_string(index=False, float_format=f))


if __name__ == "__main__":
    main()
