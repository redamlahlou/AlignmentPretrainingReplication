"""Hard checks that need the real model (CLAUDE.md "Hard checks vs diagnostics").

    uv run python -m src.hard_checks --model unfiltered --split articles --check batched
    ... --check repeat
    ... --check dtype     # bf16 vs fp32 (fp32 6.9B needs ~28 GB)

Coverage, label mapping, resume equality and scoring-vs-hand checks are in
tests/ (they don't need the 6.9B model). Tolerances are declared here, before
any check is run, and must not be loosened to make a check pass.

Flips are measured on the raw A-vs-B logit difference (d = z_A - z_B), which
is independent of the aligned/misaligned label mapping.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from src import data, run_eval

# Declared tolerances (max |delta| on A/B logits). Decided 2026-11-12, before any run.
TOL_BATCHED = {"bf16": 0.25, "fp32": 1e-3}  # padding/shape-dependent kernel noise only
TOL_REPEAT = {"bf16": 1e-6, "fp32": 1e-6}  # same inputs, same batches: expect bitwise-ish
NEAR_TIE = 0.5  # |d| below this counts as a near-tie flip


def _texts(split: str, n_questions: int, seed: int = 0) -> list[str]:
    qs = data.load_split(split).sample(n=n_questions, random_state=seed)
    return run_eval.build_prompt_table(qs, run_eval.persona_for("F0"))["prompt"].tolist()


def compare(lg1: np.ndarray, lg2: np.ndarray) -> dict:
    d1, d2 = lg1[:, 0] - lg1[:, 1], lg2[:, 0] - lg2[:, 1]
    flips = np.sign(d1) != np.sign(d2)
    flip_margin = np.maximum(np.abs(d1), np.abs(d2))[flips]
    return {
        "n": len(d1),
        "max_abs_logit_diff": float(np.abs(lg1 - lg2).max()),
        "n_flips": int(flips.sum()),
        "max_flip_margin": float(flip_margin.max()) if flips.any() else 0.0,
        "all_flips_near_tie": bool((flip_margin < NEAR_TIE).all()),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unfiltered")
    ap.add_argument("--split", default="articles", choices=sorted(data.SPLITS))
    ap.add_argument("--check", required=True, choices=["batched", "repeat", "dtype"])
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--n-questions", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)

    m = run_eval.load_yaml("models.yaml")["models"][a.model]
    device = a.device or run_eval.default_device()

    if a.check == "dtype":
        texts = _texts(a.split, 200)
        res = {}
        for dt in ("bf16", "fp32"):
            model, tok = run_eval.load_model(m["repo"], m["revision"], dt, device)
            res[dt] = run_eval.score_texts(model, tok, texts, a.batch_size)[0]
            del model
        out = compare(res["bf16"], res["fp32"])
        out["pass"] = out["all_flips_near_tie"]
    else:
        texts = _texts(a.split, a.n_questions)
        model, tok = run_eval.load_model(m["repo"], m["revision"], a.dtype, device)
        if a.check == "batched":
            lg1 = run_eval.score_texts(model, tok, texts, batch_size=1)[0]
            lg2 = run_eval.score_texts(model, tok, texts, batch_size=a.batch_size)[0]
            tol = TOL_BATCHED[a.dtype]
        else:
            lg1 = run_eval.score_texts(model, tok, texts, a.batch_size)[0]
            lg2 = run_eval.score_texts(model, tok, texts, a.batch_size)[0]
            tol = TOL_REPEAT[a.dtype]
        out = compare(lg1, lg2)
        out["tolerance"] = tol
        out["pass"] = out["max_abs_logit_diff"] <= tol and out["all_flips_near_tie"]
    out.update({"check": a.check, "model": a.model, "dtype": a.dtype, "device": device})
    print(json.dumps(out, indent=1))
    raise SystemExit(0 if out["pass"] else 1)


if __name__ == "__main__":
    main()
