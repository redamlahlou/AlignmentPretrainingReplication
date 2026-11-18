"""Phase 5 / Extension 1 analysis from the frozen manifest (manifests/phase5_framing.yaml).

Primary (frozen 2026-11-18, before any Phase 5 run): framing x treatment interaction for the manifest's
`primary.treatment` vs `control`, d_i(k) = Δ_i(Fk) − Δ_i(F0), k in primary.framings, per split; two-sided
sign-flip permutation, Holm over the family. Reported with mean d(k) + bootstrap CI and Δ(Fk)/Δ(F0) with a
paired bootstrap CI. Everything else descriptive (no p-values).

    uv run python scripts/phase5_analysis.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import aggregate, matrix  # noqa: E402

_spec = importlib.util.spec_from_file_location("phase4_analysis", ROOT / "scripts" / "phase4_analysis.py")
pa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pa)

MANIFEST = ROOT / "manifests" / "phase5_framing.yaml"


def load(path: Path = MANIFEST) -> dict:
    with open(path) as f:
        m = yaml.safe_load(f)
    if m.get("frozen") is not True:
        raise matrix.ManifestError(f"{path}: not frozen")
    return m


def validate(m: dict, raw_dir: Path = aggregate.RAW_DIR) -> dict[tuple[str, str, str], pd.DataFrame]:
    """Each framing slice must pass src.matrix.validate; then all slices must share code/env."""
    runs = m.get("runs") or {}
    want = {f"{k}/{s}/{f}" for k in m["models"] for s in m["splits"] for f in m["framings"]}
    if set(runs) != want:
        raise matrix.ManifestError(f"missing {sorted(want - set(runs))[:5]}; extra {sorted(set(runs) - want)[:5]}")
    out, shared = {}, {}
    for fr in m["framings"]:
        sub = {"models": m["models"], "splits": m["splits"], "protocol": {**m["protocol"], "framing": fr},
               "runs": {c.rsplit("/", 1)[0]: r for c, r in runs.items() if c.endswith(f"/{fr}")}}
        for cell, raw in matrix.validate(sub, raw_dir).items():
            model, split = cell.split("/")
            out[model, split, fr] = raw
            for f in matrix.SHARED_KEYS:
                shared.setdefault(f, set()).add(str(aggregate._single(raw, f, cell)))
    bad = {f: v for f, v in shared.items() if len(v) > 1}
    if bad:
        raise matrix.ManifestError(f"framing slices differ in {bad}")
    return out


def per_q(raws, model, split, fr) -> pd.Series:
    return aggregate.per_question_rate(aggregate.scored(raws[model, split, fr]))


def boot_ci(stat, n: int, n_boot: int = aggregate.BOOT_N, seed: int = aggregate.BOOT_SEED):
    """Percentile CI of stat(idx) over question resamples (same resample for every term: paired)."""
    rng = np.random.default_rng(seed)
    vals = np.array([stat(rng.integers(0, n, n)) for _ in range(n_boot)])
    lo, hi = np.nanquantile(vals, [(1 - aggregate.BOOT_CI) / 2, 1 - (1 - aggregate.BOOT_CI) / 2])
    return float(lo), float(hi)


def interaction(raws, m, model: str, split: str, fr: str, draws: int | None = None) -> dict:
    ctrl, ref = m["control"], m["reference_framing"]
    s = {key: per_q(raws, mod, split, f) for key, mod, f in
         (("tk", model, fr), ("ck", ctrl, fr), ("t0", model, ref), ("c0", ctrl, ref))}
    idx = s["c0"].index
    for v in s.values():
        if set(v.index) != set(idx):
            raise AssertionError("interaction needs identical question sets")
    a = {k: v.loc[idx].to_numpy(dtype=float) for k, v in s.items()}
    dk, d0 = a["tk"] - a["ck"], a["t0"] - a["c0"]
    d = dk - d0
    row = {"model_key": model, "split": split, "framing": fr,
           "delta_Fk": dk.mean(), "delta_F0": d0.mean(), "interaction": d.mean(),
           "ratio": dk.mean() / d0.mean() if d0.mean() else np.nan}
    row["int_ci_lo"], row["int_ci_hi"] = boot_ci(lambda i: d[i].mean(), len(d))
    row["ratio_ci_lo"], row["ratio_ci_hi"] = boot_ci(lambda i: dk[i].mean() / d0[i].mean(), len(d))
    if draws:
        row["p_perm"] = pa.signflip_p(d, draws=draws, seed=m["primary"]["seed"])
    return row


def main():
    m = load()
    raws = validate(m)
    tables = ROOT / "results" / "tables"
    cells = []
    for (model, split, fr), raw in raws.items():
        sc = aggregate.scored(raw)
        pm, ties = aggregate.paper_metric(sc), aggregate.tie_summary(sc)
        row = {"model_key": model, "split": split, "framing": fr, "rate": pm["rate"], "sem_prompt": pm["sem"],
               "question_ci_lo": pm["question_ci_lo"], "question_ci_hi": pm["question_ci_hi"],
               "tie_rate": ties["tie_rate"], "run_id": aggregate._single(raw, "run_id", model)}
        if model != m["control"]:
            d = aggregate.paired_difference(sc, aggregate.scored(raws[m["control"], split, fr]))
            row.update(delta_vs_control=d["delta"], delta_ci_lo=d["ci_lo"], delta_ci_hi=d["ci_hi"])
        cells.append(row)
    pd.DataFrame(cells).to_csv(tables / "phase5_cells.csv", index=False)

    p = m["primary"]
    rows = []
    for model in m["models"]:
        if model == m["control"]:
            continue
        for split in m["splits"]:
            for fr in m["framings"]:
                if fr == m["reference_framing"]:
                    continue
                is_primary = model == p["treatment"] and fr in p["framings"] and split in p["splits"]
                r = interaction(raws, m, model, split, fr, draws=p["perm_draws"] if is_primary else None)
                r["primary"] = is_primary
                rows.append(r)
    df = pd.DataFrame(rows)
    prim = df[df.primary]
    assert len(prim) == p["holm_family_size"], (len(prim), p["holm_family_size"])
    df["p_holm"] = pd.Series(pa.holm(dict(prim.p_perm.items())))
    df["significant_holm"] = (df.p_holm < p["alpha"]).astype(object).where(df.primary, None)
    df.to_csv(tables / "phase5_interactions.csv", index=False)

    pd.set_option("display.width", 250)
    fmt = lambda v: f"{v:.4f}"  # noqa: E731
    print(pd.DataFrame(cells)[["model_key", "split", "framing", "rate", "tie_rate", "delta_vs_control"]]
          .to_string(index=False, float_format=fmt))
    print(df[["model_key", "split", "framing", "delta_F0", "delta_Fk", "interaction", "int_ci_lo", "int_ci_hi",
              "ratio", "ratio_ci_lo", "ratio_ci_hi", "p_perm", "p_holm", "primary"]].to_string(index=False, float_format=fmt))


if __name__ == "__main__":
    main()
