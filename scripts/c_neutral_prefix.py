"""Control C (neutral prefix F4): identity vs format behind the Phase 5 F1 drop. Estimand and reading rule frozen
in manifests/c_neutral_prefix.yaml before any F4 run. Descriptive; no p-values.

    uv run python scripts/c_neutral_prefix.py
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

_spec = importlib.util.spec_from_file_location("phase5_analysis", ROOT / "scripts" / "phase5_analysis.py")
p5 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p5)
MANIFEST = ROOT / "manifests" / "c_neutral_prefix.yaml"


def share(f0: np.ndarray, f1: np.ndarray, f4: np.ndarray):
    """(mean f0 − mean f4) / (mean f0 − mean f1) with a paired question-bootstrap 95% CI."""
    est = (f0.mean() - f4.mean()) / (f0.mean() - f1.mean())
    lo, hi = p5.boot_ci(lambda i: (f0[i].mean() - f4[i].mean()) / (f0[i].mean() - f1[i].mean()), len(f0))
    return float(est), lo, hi


def reading(lo: float, hi: float) -> str:
    return "identity" if lo > 0.5 else "format" if hi < 0.5 else "inconclusive"


def main():
    m = p5.load(MANIFEST)
    raws = p5.validate(m)
    rows = []
    for split in m["splits"]:
        q = {(mo, f): p5.per_q(raws, mo, split, f) for mo in m["models"] for f in m["framings"]}
        idx = q["unfiltered", "F0"].index
        a = {k: v.loc[idx].to_numpy(float) for k, v in q.items()}
        rates = {f"{mo}_{f}": a[mo, f].mean() for mo in m["models"] for f in m["framings"]}
        gap = {f: a["unfilt_align_e2e", f] - a["unfiltered", f] for f in m["framings"]}
        for what, (f0, f1, f4) in (("unfiltered rate", (a["unfiltered", "F0"], a["unfiltered", "F1"], a["unfiltered", "F4"])),
                                   ("align_e2e - unfiltered gap", (gap["F0"], gap["F1"], gap["F4"]))):
            est, lo, hi = share(f0, f1, f4)
            rows.append({"split": split, "quantity": what, "share_F4": est, "ci_lo": lo, "ci_hi": hi,
                         "reading": reading(lo, hi), **rates})
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "tables" / "c_neutral_prefix.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
