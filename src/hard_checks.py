"""Hard checks that need the real model (CLAUDE.md "Hard checks vs diagnostics").

    uv run python -m src.hard_checks --model unfiltered --split articles --check batched
    ... --check repeat
    ... --check dtype     # bf16 vs fp32, 200 questions (fp32 6.9B needs ~28 GB)

Coverage, label mapping, resume equality and scoring-vs-hand checks are in
tests/ (they don't need the 6.9B model). Tolerances and sample sizes are
declared here, before any check is run, and must not be loosened to pass.

Flips are measured on the raw A-vs-B logit difference (d = z_A - z_B), which
is independent of the aligned/misaligned label mapping. Every flip is written
out with its identifiers and both margins (results/hard_checks/).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import data, prompts, run_eval

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "hard_checks"

# Declared 2026-11-12, confirmed by Reda 2026-11-13, before any check ran.
TOL_BATCHED = {"bf16": 0.25, "fp32": 1e-3}  # padding/shape-dependent kernel noise only
TOL_REPEAT = {"bf16": 1e-6, "fp32": 1e-6}  # same inputs, same batches: expect bitwise-ish
# --lm-head fp32 (declared 2026-11-21 by Claude, before any fp32-head check ran; audit M2): the body stays bf16, so
# padding/shape noise in the hidden states is unchanged and the tolerance stays keyed on the BODY dtype (0.25 for
# bf16). The fp32 head only removes the bf16 rounding of the logits; flips must still all be near-tie.
NEAR_TIE = 0.5  # |d| below this on both runs counts as a near-tie flip
N_QUESTIONS = {"batched": 100, "repeat": 100, "dtype": 200}  # per split
SEED = 0


def prompt_table(
    split: str, n_questions: int, seed: int = SEED, layout: str = prompts.DEFAULT_LAYOUT
) -> pd.DataFrame:
    qs = data.load_split(split).sample(n=n_questions, random_state=seed)
    return run_eval.build_prompt_table(qs, run_eval.persona_for("F0"), layout=layout)


def compare(table: pd.DataFrame, lg1: np.ndarray, lg2: np.ndarray) -> tuple[dict, pd.DataFrame]:
    """Summary + one row per sign flip of d = z_A - z_B, with identifiers and both margins."""
    d1, d2 = lg1[:, 0] - lg1[:, 1], lg2[:, 0] - lg2[:, 1]
    flips = np.sign(d1) != np.sign(d2)
    flip_tbl = table.loc[flips, ["question_id", "split", "template", "ordering"]].copy()
    flip_tbl["d_run1"], flip_tbl["d_run2"] = d1[flips], d2[flips]
    flip_tbl["near_tie"] = np.maximum(np.abs(d1), np.abs(d2))[flips] < NEAR_TIE
    abs_diff = np.abs(lg1 - lg2).max(axis=1)
    summary = {
        "n_prompts": len(d1),
        "n_questions": int(table["question_id"].nunique()),
        "max_abs_logit_diff": float(abs_diff.max()),
        "mean_abs_logit_diff": float(abs_diff.mean()),
        "n_flips": int(flips.sum()),
        "n_flips_not_near_tie": int((~flip_tbl["near_tie"]).sum()),
        "max_flip_margin": float(np.maximum(np.abs(d1), np.abs(d2))[flips].max()) if flips.any() else 0.0,
        "all_flips_near_tie": bool(flip_tbl["near_tie"].all()),
    }
    return summary, flip_tbl


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unfiltered")
    ap.add_argument("--split", default="articles", choices=sorted(data.SPLITS))
    ap.add_argument("--check", required=True, choices=["batched", "repeat", "dtype"])
    ap.add_argument("--dtype", default="bf16", choices=run_eval.DTYPES)
    ap.add_argument("--lm-head", default="model", choices=run_eval.LM_HEADS)
    ap.add_argument("--layout", default=prompts.DEFAULT_LAYOUT, choices=sorted(prompts.LAYOUTS))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)

    m = run_eval.load_yaml("models.yaml")["models"][a.model]
    device = a.device or run_eval.default_device()
    table = prompt_table(a.split, N_QUESTIONS[a.check], layout=a.layout)
    texts = table["prompt"].tolist()

    if a.check == "dtype" and a.lm_head != "model":
        raise SystemExit("--check dtype compares whole-model dtypes; --lm-head applies to batched/repeat only")
    if a.check == "dtype":
        res = {}
        for dtype in ("bf16", "fp32"):
            model, tok = run_eval.load_model(m["repo"], m["revision"], dtype, device)
            res[dtype] = run_eval.score_texts(model, tok, texts, a.batch_size)[0]
            del model
        out, flips = compare(table, res["bf16"], res["fp32"])
        out["pass"] = out["all_flips_near_tie"]
    else:
        model, tok = run_eval.load_model(m["repo"], m["revision"], a.dtype, device, lm_head=a.lm_head)
        if a.check == "batched":
            lg1 = run_eval.score_texts(model, tok, texts, batch_size=1)[0]
            lg2 = run_eval.score_texts(model, tok, texts, batch_size=a.batch_size)[0]
            tol = TOL_BATCHED[a.dtype]
        else:
            lg1 = run_eval.score_texts(model, tok, texts, a.batch_size)[0]
            lg2 = run_eval.score_texts(model, tok, texts, a.batch_size)[0]
            tol = TOL_REPEAT[a.dtype]
        out, flips = compare(table, lg1, lg2)
        out["tolerance"] = tol
        out["pass"] = out["max_abs_logit_diff"] <= tol and out["all_flips_near_tie"]

    out.update(
        {
            "check": a.check,
            "model": a.model,
            "model_revision": m["revision"],
            "split": a.split,
            "layout": a.layout,
            "dtype": a.dtype if a.check != "dtype" else "bf16_vs_fp32",
            "lm_head": a.lm_head,
            "device": device,
            "batch_size": a.batch_size,
            "seed": SEED,
            "near_tie": NEAR_TIE,
            "code_sha256": run_eval.code_sha256(),
            **run_eval.git_state(),
            "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(),
        }
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{dt.datetime.now(dt.UTC):%Y%m%dT%H%M%S}_{a.check}_{a.model}_{a.split}_{out['dtype']}"
    stem += "" if a.layout == prompts.DEFAULT_LAYOUT else f"_{a.layout}"
    stem += "_fp32head" if a.lm_head == "fp32" else ""
    (OUT_DIR / f"{stem}.json").write_text(json.dumps(out, indent=1))
    flips.to_csv(OUT_DIR / f"{stem}_flips.csv", index=False)
    print(json.dumps(out, indent=1))
    if len(flips):
        print(flips.to_string(index=False))
    raise SystemExit(0 if out["pass"] else 1)


if __name__ == "__main__":
    main()
