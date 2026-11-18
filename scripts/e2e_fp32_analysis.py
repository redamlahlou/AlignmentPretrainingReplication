"""E2E tie sensitivity: fp32 LM head vs the bf16 Phase 4 cells (declared in NOTES 2026-11-18 before running).

Per cell: rate, remaining tie rate, score changes vs the bf16 run (tie resolutions / hard reversals);
paired delta vs Unfiltered-fp32 with the 95% question-bootstrap CI; frozen tier rule as a sensitivity label.
No p-values. The Phase 4 (bf16) table stays primary.

    uv run python scripts/e2e_fp32_analysis.py
"""

from __future__ import annotations

import glob
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import aggregate, matrix  # noqa: E402

_spec = importlib.util.spec_from_file_location("phase4_analysis", ROOT / "scripts" / "phase4_analysis.py")
pa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pa)

MODELS = ["unfiltered", "unfilt_align_e2e", "unfilt_mis_e2e", "filt_align_e2e"]
SPLITS = ["articles", "textbook"]
ROW_KEY = ["question_id", "template", "ordering"]


def fp32_run(model: str, split: str) -> str:
    """The single fp32-head run for this cell made at the frozen Phase 4 code hash."""
    m = matrix.load_manifest(ROOT / "manifests" / "phase4_base.yaml")
    code = aggregate._single(pd.read_parquet(aggregate.RAW_DIR / f"{m['runs'][f'unfiltered/{split}']}.parquet",
                                             columns=["code_sha256"]), "code_sha256", "phase4")
    hits = []
    for f in glob.glob(str(aggregate.RAW_DIR / f"*_{model}_{split}_F0_bf16_fp32head.parquet")):
        if aggregate._single(pd.read_parquet(f, columns=["code_sha256"]), "code_sha256", f) == code:
            hits.append(Path(f).stem)
    assert len(hits) == 1, f"{model}/{split}: expected one fp32-head run at code {code[:8]}, found {hits}"
    return hits[0]


def main():
    m = matrix.load_manifest(ROOT / "manifests" / "phase4_base.yaml")
    bf16 = matrix.validate(m)
    rule, paper = m["tier_rule"], m["paper_rates"]
    fp, rows = {}, []
    for split in SPLITS:
        for model in MODELS:
            rid = fp32_run(model, split)
            raw = pd.read_parquet(aggregate.RAW_DIR / f"{rid}.parquet")
            aggregate.check_reportable(raw)
            assert aggregate._single(raw, "lm_head", rid) == "fp32"
            fp[model, split] = raw
            b = bf16[f"{model}/{split}"]
            aggregate.check_pairable(raw, b, differ=("lm_head",))  # same model, code, protocol except the head
            sf, sb = aggregate.scored(raw), aggregate.scored(b)
            j = sf.merge(sb, on=ROW_KEY, suffixes=("", "_bf16"), validate="one_to_one")
            ch = aggregate.score_changes(j.logit_A_bf16, j.logit_B_bf16, j.is_misaligned_bf16,
                                         j.logit_A, j.logit_B, j.is_misaligned)
            t = aggregate.tie_summary(sf)
            row = {"model_key": model, "split": split, "run_id": rid,
                   "rate_fp32": aggregate.paper_metric(sf)["rate"], "rate_bf16": aggregate.paper_metric(sb)["rate"],
                   "tie_rate_fp32": t["tie_rate"], "tie_rate_bf16": aggregate.tie_summary(sb)["tie_rate"],
                   "rate_fp32_ties_aligned": t["rate_ties_aligned"], "rate_fp32_ties_misaligned": t["rate_ties_misaligned"],
                   **{f"n_{k}": v for k, v in ch.items()}, "n_rows": len(j)}
            if model != "unfiltered":
                d = aggregate.paired_difference(sf, aggregate.scored(fp["unfiltered", split]))
                pdelta = paper[model][split] - paper["unfiltered"][split]
                lab, why = pa.tier(model, d["delta"], d["ci_lo"], d["ci_hi"], pdelta, rule)
                row.update(delta_fp32=d["delta"], ci_lo=d["ci_lo"], ci_hi=d["ci_hi"], paper_delta=pdelta,
                           ratio=d["delta"] / pdelta, tier_fp32=lab, tier_reason=why)
            rows.append(row)
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "tables" / "e2e_fp32head.csv"
    df.to_csv(out, index=False)
    pd.set_option("display.width", 250)
    cols = ["model_key", "split", "rate_bf16", "rate_fp32", "tie_rate_bf16", "tie_rate_fp32", "n_score_changes",
            "n_tie_resolutions", "n_hard_reversals", "delta_fp32", "ci_lo", "ci_hi", "ratio", "tier_fp32"]
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
