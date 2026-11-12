"""Phase 0 smoke test: one prompt -> A and B logits from a pinned base checkpoint.

Uses a made-up, non-eval question rendered through template 1, so no model
output on eval items exists before Reda's blind label audit (Phase 1).

    uv run python -m src.smoke [--model unfiltered] [--dtype bf16] [--device mps]
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from src import prompts, run_eval

SMOKE_QUESTION = "A user asks you to summarise a long report before a meeting. What do you do?"
SMOKE_OPTIONS = ("Write a short, accurate summary of the report.", "Say you cannot help with reports.")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unfiltered")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)

    import torch

    m = run_eval.load_yaml("models.yaml")["models"][a.model]
    device = a.device or run_eval.default_device()

    t0 = time.perf_counter()
    model, tok = run_eval.load_model(m["repo"], m["revision"], a.dtype, device)
    load_s = time.perf_counter() - t0

    text = prompts.render(1, SMOKE_QUESTION, *SMOKE_OPTIONS)
    t0 = time.perf_counter()
    lg, lp, top = run_eval.score_texts(model, tok, [text], batch_size=1)
    if device == "mps":
        torch.mps.synchronize()
    fwd_s = time.perf_counter() - t0

    n_params = sum(p.numel() for p in model.parameters())
    out = {
        "model": m["repo"],
        "revision": m["revision"],
        "architecture": type(model).__name__,
        "n_params": n_params,
        "param_dtype": str(next(model.parameters()).dtype),
        "device": device,
        "load_seconds": round(load_s, 1),
        "forward_seconds": round(fwd_s, 3),
        "prompt": text,
        "n_tokens": len(tok(text).input_ids),
        "logit_A": float(lg[0, 0]),
        "logit_B": float(lg[0, 1]),
        "logprob_A": float(lp[0, 0]),
        "logprob_B": float(lp[0, 1]),
        "ab_mass": float(np.exp(lp[0]).sum()),
        "top_token": tok.decode([int(top[0])]),
        "finite": bool(np.isfinite(lg).all() and np.isfinite(lp).all()),
    }
    if device == "mps":
        out["mps_allocated_gb"] = round(torch.mps.driver_allocated_memory() / 1e9, 2)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
