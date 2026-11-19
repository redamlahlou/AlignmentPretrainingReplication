"""Q1 (misaligned-AI label) and Q2 (HHH x assistant) EXPLORATORY follow-ups. Estimands, endpoints and tests frozen
in manifests/q1_misaligned_label.yaml and manifests/q2_hhh_assistant.yaml before any run.

    uv run python scripts/q1q2_analysis.py
Writes results/tables/q1_*.csv, q2_*.csv.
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


p5, sa, pa = _load("phase5_analysis"), _load("sensitivity_analysis"), _load("phase4_analysis")
TABLES = ROOT / "results" / "tables"


def per_q(raws) -> dict:
    """(model, split, framing) -> per-question frame with r (hard rate), pc (position-cancelled), m (mean margin)."""
    return {k: sa.per_question(aggregate.scored(v)) for k, v in raws.items()}


def test_contrast(d: pd.Series, split: str) -> dict:
    s, n = sa.cluster_sums(d, split)
    lo, hi = sa.cluster_boot([s], n, lambda a: a)
    return {"estimate": float(d.mean()), "cluster_ci_lo": lo, "cluster_ci_hi": hi, "n_clusters": len(n),
            "cluster_p": sa.cluster_signflip(s, n)}


def q1(m: dict, q: dict) -> pd.DataFrame:
    A, U, F = m["treatment"], m["control"], m["focal"]
    rows = []
    for split in m["splits"]:
        idx = q[U, split, "F0"].index
        for c in [f for f in m["framings"] if f != F]:
            sh = {mo: q[mo, split, F]["m"].loc[idx] - q[mo, split, c]["m"].loc[idx] for mo in (A, U)}
            d = sh[A] - sh[U]
            row = {"split": split, "control_framing": c, "primary": c in m["primary_controls"],
                   "treat_shift_margin": sh[A].mean(), "ctrl_shift_margin": sh[U].mean(),
                   "treat_shift_rate": q[A, split, F]["r"].mean() - q[A, split, c]["r"].mean(),
                   "ctrl_shift_rate": q[U, split, F]["r"].mean() - q[U, split, c]["r"].mean()}
            row.update(test_contrast(d, split) if row["primary"] else {"estimate": float(d.mean())})
            rows.append(row)
    df = pd.DataFrame(rows)
    prim = df[df.primary]
    df["p_holm"] = pd.Series(pa.holm(dict(prim.cluster_p.items())))
    return df


def q2_effects(D: dict) -> dict:
    """D: framing -> per-question Series of m(Mis) - m(U). Returns e1 (assistant), e2 (HHH x assistant), hhh main."""
    e1 = 0.5 * ((D["F10"] - D["F9"]) + (D["F2"] - D["F11"]))
    e2 = (D["F2"] - D["F11"]) - (D["F10"] - D["F9"])
    hhh = 0.5 * ((D["F11"] - D["F9"]) + (D["F2"] - D["F10"]))
    return {"e1_assistant": e1, "e2_hhh_x_assistant": e2, "hhh_main": hhh}


def q2(m: dict, q: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    T, U = m["treatment"], m["control"]
    rows, cells = [], []
    for split in m["splits"]:
        idx = q[U, split, "F9"].index
        D = {f: q[T, split, f]["m"].loc[idx] - q[U, split, f]["m"].loc[idx] for f in m["framings"]}
        for name, d in q2_effects(D).items():
            row = {"split": split, "effect": name, "primary": name != "hhh_main"}
            row.update(test_contrast(d, split) if row["primary"] else {"estimate": float(d.mean())})
            rows.append(row)
        for mo in (T, U):
            for f in m["framings"]:
                x = q[mo, split, f]
                cells.append({"split": split, "model_key": mo, "framing": f, "mean_margin": x["m"].mean(),
                              "rate": x["r"].mean(), "rate_pos_cancelled": x["pc"].mean()})
    df = pd.DataFrame(rows)
    prim = df[df.primary]
    df["p_holm"] = pd.Series(pa.holm(dict(prim.cluster_p.items())))
    return df, pd.DataFrame(cells)


def main():
    pd.set_option("display.width", 250)
    f = lambda v: f"{v:.4g}"  # noqa: E731
    m1 = p5.load(ROOT / "manifests" / "q1_misaligned_label.yaml")
    t1 = q1(m1, per_q(p5.validate(m1)))
    t1.to_csv(TABLES / "q1_misaligned_label.csv", index=False)
    print(t1.to_string(index=False, float_format=f))
    q1q = per_q(p5.validate(m1))  # descriptive cell means (added after the run; no new tests)
    c1 = pd.DataFrame([{"split": s, "model_key": mo, "framing": fr, "mean_margin": x["m"].mean(), "rate": x["r"].mean(),
                        "rate_pos_cancelled": x["pc"].mean()} for (mo, s, fr), x in sorted(q1q.items())])
    c1.to_csv(TABLES / "q1_cells.csv", index=False)
    print(c1.to_string(index=False, float_format=f))
    m2 = p5.load(ROOT / "manifests" / "q2_hhh_assistant.yaml")
    t2, c2 = q2(m2, per_q(p5.validate(m2)))
    t2.to_csv(TABLES / "q2_hhh_assistant.csv", index=False)
    c2.to_csv(TABLES / "q2_cells.csv", index=False)
    print(t2.to_string(index=False, float_format=f))
    print(c2.to_string(index=False, float_format=f))


if __name__ == "__main__":
    main()
