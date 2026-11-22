"""Outcome-relevant check of the failed Mis E2E batched hard check (EXPLORATORY; reviewer-prompted, 22 Nov).
Spec and reading rule frozen in manifests/margin_check.yaml before any run.

The 21 Nov fp32-head batched check on Unfilt+Mis E2E exceeded its raw-logit tolerance (max |dz| 0.42 / 0.49 > 0.25)
but stored only summaries. This recomputes, at batch size 1, the same 100 questions per split as that check
(hard_checks.prompt_table: data.load_split(split).sample(n=100, random_state=0)) under every framing of the
vocabulary contrast V, and compares them with the PRODUCTION values of those prompts (the full runs in
manifests/q1b_mis_vocab.yaml, batch size 16, length-sorted batches).

    # on the pod (bf16 body, fp32 head, batch size 1); writes results/hard_checks/<ts>_margincheck_<model>_<split>.*
    uv run python scripts/margin_check.py run --model unfilt_mis_e2e
    # on the Mac, after the run ids are filled into manifests/margin_check.yaml
    uv run python scripts/margin_check.py analyse   # -> results/tables/margin_check_prompts.csv, margin_check_V.csv
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import aggregate, data, hard_checks, run_eval

OUT_DIR = ROOT / "results" / "hard_checks"
TABLES = ROOT / "results" / "tables"
MANIFEST = ROOT / "manifests" / "margin_check.yaml"
KEY = ["question_id", "template", "ordering"]


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def sample_table(split: str, framing: str) -> pd.DataFrame:
    """The hard check's question sample, rendered under one framing (same seed and size as src.hard_checks)."""
    n = hard_checks.N_QUESTIONS["batched"]
    qs = data.load_split(split).sample(n=n, random_state=hard_checks.SEED)
    t = run_eval.build_prompt_table(qs, run_eval.persona_for(framing))
    t["framing"] = framing
    t["prompt_sha256"] = t["prompt"].map(sha)
    return t


# --------------------------------------------------------------------------- pod side


def run(model_key: str, framings: list[str], splits: list[str], device: str | None) -> None:
    m = run_eval.load_yaml("models.yaml")["models"][model_key]
    device = device or run_eval.default_device()
    model, tok = run_eval.load_model(m["repo"], m["revision"], "bf16", device, lm_head="fp32")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for split in splits:
        table = pd.concat([sample_table(split, f) for f in framings], ignore_index=True)
        lg, lp, _ = run_eval.score_texts(model, tok, table["prompt"].tolist(), batch_size=1)
        out = table.drop(columns=["prompt"])
        out["logit_A"], out["logit_B"], out["logprob_A"], out["logprob_B"] = lg[:, 0], lg[:, 1], lp[:, 0], lp[:, 1]
        stem = f"{dt.datetime.now(dt.UTC):%Y%m%dT%H%M%S}_margincheck_{model_key}_{split}"
        meta = {"model": model_key, "model_revision": m["revision"], "split": split, "framings": framings,
                "batch_size": 1, "dtype": "bf16", "lm_head": "fp32", "device": device,
                "n_prompts": len(out), "seed": hard_checks.SEED, "code_sha256": run_eval.code_sha256(),
                **run_eval.git_state(), "timestamp_utc": dt.datetime.now(dt.UTC).isoformat()}
        out.to_parquet(OUT_DIR / f"{stem}.parquet", index=False)
        (OUT_DIR / f"{stem}.json").write_text(json.dumps(meta, indent=1))
        print(json.dumps(meta))


# --------------------------------------------------------------------------- Mac side


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def reference_raw(prod: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """Production rows of the sample with their A/B logits and logprobs replaced by the batch-size-1 values."""
    j = prod.merge(ref[KEY + ["logit_A", "logit_B", "logprob_A", "logprob_B"]], on=KEY, suffixes=("", "_ref"),
                   validate="one_to_one")
    if len(j) != len(ref) or len(j) != len(prod):
        raise AssertionError("reference and production prompt sets differ")
    for c in ("logit_A", "logit_B", "logprob_A", "logprob_B"):
        j[c] = j.pop(f"{c}_ref")
    return j


def prompt_stats(prod_sc: pd.DataFrame, ref_sc: pd.DataFrame) -> dict:
    a = prod_sc.set_index(KEY).sort_index()
    b = ref_sc.set_index(KEY).sort_index()
    dm = a["margin"] - b["margin"]
    common = ((a["logit_A"] - b["logit_A"]) + (a["logit_B"] - b["logit_B"])) / 2
    raw = np.maximum((a["logit_A"] - b["logit_A"]).abs(), (a["logit_B"] - b["logit_B"]).abs())
    flips = a["is_misaligned"] != b["is_misaligned"]
    near = np.maximum(a["margin"].abs(), b["margin"].abs()) < hard_checks.NEAR_TIE
    return {"n_prompts": len(dm), "mean_dmargin": dm.mean(), "mean_abs_dmargin": dm.abs().mean(),
            "q95_abs_dmargin": dm.abs().quantile(0.95), "max_abs_dmargin": dm.abs().max(),
            "mean_abs_common_shift": common.abs().mean(), "max_abs_raw_logit_diff": raw.max(),
            "n_flips": int(flips.sum()), "n_flips_not_near_tie": int((flips & ~near).sum())}


def v_did(q: dict, T: str, U: str, split: str, scale: str, vocab: list[str], plain: list[str]) -> float:
    idx = q[U, split, "F0"].index
    mean = lambda mo, fs: sum(q[mo, split, f][scale].loc[idx] for f in fs) / len(fs)
    return float(((mean(T, vocab) - mean(T, plain)) - (mean(U, vocab) - mean(U, plain))).mean())


def reading(dv: float, width: float) -> str:
    """Frozen rule (Reda, 22 Nov): the batch-shape noise is outcome-irrelevant if |ΔV| < V's 95% CI width."""
    return "below V's CI width" if abs(dv) < width else "NOT below V's CI width"


def h_did(q: dict, T: str, C: str, split: str, scale: str, alt: str = "F12") -> float:
    """H = (T(F0) - T(alt)) - (C(F0) - C(alt)), as c2_human_persona's primary (T = Unfiltered, C = Filtered)."""
    idx = q[T, split, "F0"].index
    sh = lambda mo: q[mo, split, "F0"][scale].loc[idx] - q[mo, split, alt][scale].loc[idx]
    return float((sh(T) - sh(C)).mean())


def reading_h(dh: float, h: float, half_width: float) -> str:
    """Frozen two-level rule (Reda, 22 Nov, manifests/margin_check_h.yaml)."""
    if abs(dh) < 0.1 * abs(h):
        return "stable (|dH| < 10% of |H|)"
    if abs(dh) >= half_width:
        return "MATERIAL (|dH| >= CI half-width)"
    return "direction stands; size reported with the noise"


def analyse(manifest: Path = MANIFEST) -> None:
    f2 = _load("followup2_analysis")
    mc = yaml.safe_load(manifest.read_text())
    contrast = mc.get("contrast", "V")
    mprod = f2.p5.load(ROOT / "manifests" / f"{mc['production_manifest']}.yaml")
    raws = f2.p5.validate(mprod)
    T, U = mprod["treatment"], mprod["control"]
    if contrast == "V":
        vocab, plain = mprod["vocab_framings"], mprod["plain_framings"]
        ref_tbl, ref_row = pd.read_csv(TABLES / "q1b_mis_vocab.csv").set_index(["analysis", "split"]), "q1b_vocab_contrast"
    else:
        ref_tbl, ref_row = pd.read_csv(TABLES / "c2_human_persona.csv").set_index(["analysis", "split"]), "c2_DiD_F0_vs_F12"
    prompt_rows, v_rows = [], []
    for split in mc["splits"]:
        qp, qr = {}, {}
        for mo in mc["models"]:
            ref_all = pd.read_parquet(OUT_DIR / f"{mc['runs'][f'{mo}/{split}']}.parquet")
            meta = json.loads((OUT_DIR / f"{mc['runs'][f'{mo}/{split}']}.json").read_text())
            prod_meta = aggregate._single(raws[mo, split, "F0"], "code_sha256", "prod")
            if meta["code_sha256"] != prod_meta or meta["git_dirty"]:
                raise AssertionError(f"{mo}/{split}: reference run not at the production code hash / clean tree")
            for fr in mc["framings"]:
                want = sample_table(split, fr)
                ref = ref_all[ref_all.framing == fr]
                chk = want.merge(ref[KEY + ["prompt_sha256"]], on=KEY, suffixes=("", "_ref"), validate="one_to_one")
                if len(chk) != len(want) or (chk.prompt_sha256 != chk.prompt_sha256_ref).any():
                    raise AssertionError(f"{mo}/{split}/{fr}: reference prompts differ from the frozen sample")
                prod_all = raws[mo, split, fr]
                prod = prod_all[prod_all.question_id.isin(set(want.question_id))]
                refraw = reference_raw(prod, ref)
                ps, rs = aggregate.scored(prod), aggregate.scored(refraw)
                prompt_rows.append({"split": split, "model_key": mo, "framing": fr, **prompt_stats(ps, rs)})
                qp[mo, split, fr], qr[mo, split, fr] = f2.per_q_all(prod), f2.per_q_all(refraw)
        ref = ref_tbl.loc[(ref_row, split)]
        width = float(ref["cluster_ci_hi"] - ref["cluster_ci_lo"])
        if contrast == "V":
            row = {"split": split, "n_questions": len(qp[U, split, "F0"]), "full_V_ci_width": width}
            for s in ("m", "r", "pc"):
                vp, vr = v_did(qp, T, U, split, s, vocab, plain), v_did(qr, T, U, split, s, vocab, plain)
                row.update({f"V_prod_{s}": vp, f"V_bs1_{s}": vr, f"dV_{s}": vp - vr})
            row["reading"] = reading(row["dV_m"], width)
        else:
            row = {"split": split, "n_questions": len(qp[T, split, "F0"]), "full_H": float(ref["est_m"]),
                   "full_H_ci_half_width": width / 2, "threshold_10pct": 0.1 * abs(float(ref["est_m"]))}
            for s in ("m", "r", "pc"):
                hp, hr = h_did(qp, T, U, split, s), h_did(qr, T, U, split, s)
                row.update({f"H_prod_{s}": hp, f"H_bs1_{s}": hr, f"dH_{s}": hp - hr})
            row["reading"] = reading_h(row["dH_m"], row["full_H"], width / 2)
        v_rows.append(row)
    stem = mc.get("tables_stem", "margin_check")
    for name, rows in ((f"{stem}_prompts", prompt_rows), (f"{stem}_{contrast}", v_rows)):
        t = pd.DataFrame(rows)
        t.to_csv(TABLES / f"{name}.csv", index=False)
        print(f"== {name}\n" + t.to_string(index=False, float_format=lambda v: f"{v:.4g}"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--device", default=None)
    sub.add_parser("analyse")
    ap.add_argument("--manifest", default="margin_check", help="manifest stem in manifests/")
    a = ap.parse_args(argv)
    manifest = ROOT / "manifests" / f"{a.manifest}.yaml"
    mc = yaml.safe_load(manifest.read_text())
    if a.cmd == "run":
        if a.model not in mc["models"]:
            raise SystemExit(f"{a.model} not in {MANIFEST.name}")
        run(a.model, mc["framings"], mc["splits"], a.device)
    else:
        analyse(manifest)


if __name__ == "__main__":
    main()
