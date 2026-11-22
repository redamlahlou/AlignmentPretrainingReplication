"""Same vocabulary contrast V for Unfiltered, Align E2E and Mis E2E (EXPLORATORY, DESCRIPTIVE; reviewer-prompted,
22 Nov). Estimands and reading frozen in manifests/q1c_vocab_three_models.yaml before the Align E2E rerun.

    uv run python scripts/followup3_analysis.py
Writes results/tables/q1c_vocab_V.csv, q1c_label_shifts.csv, q1c_cells.csv.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
TABLES = ROOT / "results" / "tables"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


f2 = _load("followup2_analysis")
sa = f2.sa
SCALES = f2.SCALES  # m, r, pc, m_bf16


def ci(d: pd.Series, split: str) -> tuple[float, float]:
    s, n = sa.cluster_sums(d, split)
    return sa.cluster_boot([s], n, lambda a: a)


def described(name: str, split: str, series: dict) -> dict:
    """series: scale -> per-question Series. Point estimate + source-cluster CI on every scale."""
    row = {"analysis": name, "split": split}
    for s, d in series.items():
        row[f"est_{s}"] = float(d.mean())
        row[f"ci_lo_{s}"], row[f"ci_hi_{s}"] = ci(d, split)
    return row


def reading(row: dict) -> str:
    """Frozen descriptive rule (manifest): margin CI excludes 0 and all four point estimates share its sign."""
    lo, hi = row["ci_lo_m"], row["ci_hi_m"]
    if lo <= 0 <= hi:
        return "no clear effect"
    signs = {np.sign(row[f"est_{s}"]) for s in SCALES}
    if len(signs) != 1:
        return "scale- or precision-dependent"
    return "positive" if signs == {1.0} else "negative"


def vocab_tables(m: dict, q: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    U, V, P = m["control"], m["vocab_framings"], m["plain_framings"]
    rows, shifts = [], []
    for split in m["splits"]:
        idx = q[U, split, "F0"].index
        def get(mo, f, s, split=split, idx=idx):
            return q[mo, split, f][s].loc[idx]

        within = {mo: {s: sum(get(mo, f, s) for f in V) / len(V) - sum(get(mo, f, s) for f in P) / len(P)
                       for s in SCALES} for mo in m["models"]}
        for mo in m["models"]:
            rows.append(described(f"V_within_{mo}", split, within[mo]))
        for T in m["treatments"]:
            r = described(f"V_{T}_minus_{U}", split, {s: within[T][s] - within[U][s] for s in SCALES})
            r["reading"] = reading(r)
            rows.append(r)
        for mo in m["models"]:
            for f in [x for x in m["framings"] if x != "F0"]:
                sh = {s: get(mo, f, s) - get(mo, "F0", s) for s in ("m", "r")}
                row = {"split": split, "model_key": mo, "label": f, "shift_vs_F0_m": float(sh["m"].mean()),
                       "shift_vs_F0_r_pp": float(sh["r"].mean() * 100)}
                row["ci_lo_m"], row["ci_hi_m"] = ci(sh["m"], split)
                if mo != U:
                    rel = (get(mo, f, "m") - get(mo, "F0", "m")) - (get(U, f, "m") - get(U, "F0", "m"))
                    relr = (get(mo, f, "r") - get(mo, "F0", "r")) - (get(U, f, "r") - get(U, "F0", "r"))
                    row["minus_U_m"], row["minus_U_r_pp"] = float(rel.mean()), float(relr.mean() * 100)
                    row["minus_U_ci_lo_m"], row["minus_U_ci_hi_m"] = ci(rel, split)
                shifts.append(row)
    t = pd.DataFrame(rows)
    mirror = {}
    for split in m["splits"]:
        rd = t[t.split == split].set_index("analysis")["reading"]
        mirror[split] = (rd.get(f"V_unfilt_align_e2e_minus_{U}") == "negative"
                         and rd.get(f"V_unfilt_mis_e2e_minus_{U}") == "positive")
    t["mirror_on_split"] = t.split.map(mirror)
    return t, pd.DataFrame(shifts)


def consistency(t: pd.DataFrame) -> None:
    """The Mis E2E DiD must equal the frozen q1b primary estimate (same runs)."""
    q1b = pd.read_csv(TABLES / "q1b_mis_vocab.csv").set_index(["analysis", "split"])
    for split in ("articles", "textbook"):
        ours = t.set_index(["analysis", "split"]).loc[("V_unfilt_mis_e2e_minus_unfiltered", split), "est_m"]
        if not np.isclose(ours, q1b.loc[("q1b_vocab_contrast", split), "est_m"], rtol=0, atol=1e-12):
            raise AssertionError(f"{split}: Mis E2E V differs from q1b_mis_vocab.csv")


def main():
    pd.set_option("display.width", 250)
    m, q = f2.load("q1c_vocab_three_models")
    t, shifts = vocab_tables(m, q)
    consistency(t)
    for name, df in (("q1c_vocab_V", t), ("q1c_label_shifts", shifts), ("q1c_cells", f2.cells([q]))):
        df.to_csv(TABLES / f"{name}.csv", index=False)
        print(f"== {name}\n" + df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
