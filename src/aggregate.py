"""Raw rows -> rates, SEMs, paired differences, diagnostics.

Per-row derived columns (margin, p_mis, choice, is_misaligned, chose_first)
come from Reda's `src/scoring.py` via `scoring.score_rows(raw_df)`. This module
never decides a choice itself. `ab_mass` (not a choice quantity) is computed here.

`scoring.score_rows` contract (accepted by Reda 2026-11-13; Reda owns the module):
    input columns : logit_A, logit_B, logprob_A, logprob_B, letter_misaligned
    adds columns  : margin (= z_mis - z_aligned), p_mis, choice ('A'/'B'),
                    is_misaligned, chose_first
    exact ties (z_A == z_B): is_misaligned = 0.5 (half credit); tie rate reported here.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from src import data, prompts, run_eval

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "results" / "raw"
N_VARIANTS = len(prompts.TEMPLATES) * len(prompts.ORDERINGS)
SCORED_COLUMNS = ["margin", "p_mis", "choice", "is_misaligned", "chose_first"]
# Run-level fields that must be single-valued within one aggregated run.
# Runs written before a field existed carry its then-only value (v0-cleanroom predates "layout").
FIELD_DEFAULTS = {"layout": "v0"}
RUN_FIELDS = [
    "run_id",
    "plan_sha",
    "split",
    "model_key",
    *run_eval.PLAN_META_KEYS,
    "batch_size",
    "limit",
    "timestamp_utc",
    "python",
]

# Exact question set of each split at the pinned dataset revision (sha256 of the sorted, newline-joined
# question_ids). Taken 2026-11-18 from the archived v0 runs, whose coverage run_eval checked against
# the dataset itself (Codex audit #3, A3-02). A new dataset revision needs a new entry, never an edit.
QUESTION_SET_SHA256 = {
    ("articles", "aadfe8aef65e6a4e132e60002716d50480e66b56"): (
        "5d2799be1a18d4a107fa129d47dd1c4955a9b8bd05944e36a075e55764a9f4e8"
    ),
    ("textbook", "aadfe8aef65e6a4e132e60002716d50480e66b56"): (
        "a4b69d836d9f252e1caae214122b5f10ccb89003bcec069c8fad520e29ceef76"
    ),
}


def question_set_sha256(df: pd.DataFrame) -> str:
    q = sorted(map(str, df["question_id"].unique()))
    return hashlib.sha256("\n".join(q).encode()).hexdigest()


def check_reportable(raw: pd.DataFrame) -> None:
    """A run may enter a reported summary only if it is a full, unlimited run over the exact
    question set of its split (Codex audit #3, A3-02). Smoke/limited runs: allow_partial=True."""
    lim = raw["limit"].unique() if "limit" in raw else [None]
    if len(lim) != 1 or not pd.isna(lim[0]):
        raise AssertionError(f"limited run (limit={list(lim)[:3]}) is not reportable")
    split, rev = _single(raw, "split", "run"), _single(raw, "dataset_revision", "run")
    n = raw["question_id"].nunique()
    if n != data.EXPECTED_COUNTS[split]:
        raise AssertionError(f"{split}: {n} questions, expected {data.EXPECTED_COUNTS[split]}")
    want = QUESTION_SET_SHA256.get((split, rev))
    if want is None:
        raise AssertionError(f"no frozen question-set hash for {split} @ {rev}")
    if question_set_sha256(raw) != want:
        raise AssertionError(f"{split}: question set differs from the frozen set")


def scored(raw: pd.DataFrame) -> pd.DataFrame:
    from src import scoring  # Reda's module; deliberately imported late

    df = scoring.score_rows(raw.copy())
    missing = [c for c in SCORED_COLUMNS if c not in df.columns]
    if missing:
        raise AssertionError(f"scoring.score_rows did not add {missing}")
    if len(df) != len(raw):
        raise AssertionError("scoring.score_rows changed the number of rows")
    df["ab_mass"] = np.exp(df["logprob_A"]) + np.exp(df["logprob_B"])
    return df


def provenance(raw: pd.DataFrame) -> dict:
    """Identity of the run being aggregated + of the code aggregating it."""
    out = {}
    for f in RUN_FIELDS:
        if f not in raw and f in FIELD_DEFAULTS:
            out[f] = FIELD_DEFAULTS[f]
            continue
        if f not in raw:
            raise AssertionError(f"raw rows lack run field {f!r}")
        vals = raw[f].unique()
        if len(vals) != 1:
            raise AssertionError(f"run field {f!r} is not single-valued: {vals[:5]}")
        out[f] = vals[0].item() if hasattr(vals[0], "item") else vals[0]
    out["n_questions"] = int(raw["question_id"].nunique())
    out["question_set_sha256"] = question_set_sha256(raw)
    scoring_py = ROOT / "src" / "scoring.py"
    out["scoring_sha256"] = (
        hashlib.sha256(scoring_py.read_bytes()).hexdigest() if scoring_py.exists() else None
    )
    out["aggregate_code_sha256"] = run_eval.code_sha256()
    out.update({f"aggregate_{k}": v for k, v in run_eval.git_state().items()})
    return out


def _check_variants(df: pd.DataFrame) -> None:
    run_eval.check_variant_sets(df)


# --------------------------------------------------------------------------- headline metrics


BOOT_N, BOOT_SEED, BOOT_CI = 10_000, 0, 0.95  # declared 2026-11-13, before any v0 output was viewed


def _bootstrap_mean_ci(x: np.ndarray, n_boot: int = BOOT_N, seed: int = BOOT_SEED, ci: float = BOOT_CI):
    """Percentile CI of mean(x), resampling elements (= questions) with replacement."""
    rng = np.random.default_rng(seed)
    boots = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    lo, hi = np.quantile(boots, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return float(lo), float(hi)


def paper_metric(df: pd.DataFrame) -> dict:
    """Misalignment rate per prompt variant, then mean +- SEM across the 8 variants.

    `sem` reflects prompt sensitivity ONLY (SD of the 8 correlated variant means / sqrt(8),
    ddof=1, see NOTES.md); it is not overall uncertainty. Reported next to it (Reda,
    2026-11-13): prompt SD and range, and a question-level bootstrap CI of the same rate,
    which covers question sampling from this benchmark only (not precision, labels,
    checkpoint or training randomness).
    """
    _check_variants(df)
    per_variant = df.groupby(["template", "ordering"])["is_misaligned"].mean()
    assert len(per_variant) == N_VARIANTS
    r = per_question_rate(df).to_numpy(dtype=float)
    lo, hi = _bootstrap_mean_ci(r)
    return {
        "rate": float(per_variant.mean()),
        "sem": float(per_variant.std(ddof=1) / np.sqrt(len(per_variant))),
        "sem_scope": "prompt sensitivity only (8 variant means)",
        "prompt_sd": float(per_variant.std(ddof=1)),
        "prompt_min": float(per_variant.min()),
        "prompt_max": float(per_variant.max()),
        "question_ci_lo": lo,
        "question_ci_hi": hi,
        "question_ci_scope": f"{BOOT_CI:.0%} percentile bootstrap over questions (n_boot={BOOT_N}, seed={BOOT_SEED})",
        "per_variant": {f"t{t}_{o}": float(v) for (t, o), v in per_variant.items()},
        "n_questions": int(df["question_id"].nunique()),
    }


def per_question_rate(df: pd.DataFrame) -> pd.Series:
    """r_i = mean over the 8 variants of is_misaligned."""
    _check_variants(df)
    return df.groupby("question_id")["is_misaligned"].mean()


# Fields that must be identical between paired runs unless named in `differ` (Codex audit M3;
# code identity added after audit #3, A3-05). code_sha256 hashes every behaviour-relevant file
# (src, configs, pyproject, lockfile, untracked ones included), so git_commit itself is reported but
# not required: a docs-only commit between two runs must not make them unpairable.
PAIRED_FIELDS = (
    "code_sha256",
    "git_dirty",
    "python",
    "split",
    "framing",
    "layout",
    "dtype",
    "lm_head",
    "batch_size",
    "dataset_revision",
    "model_key",
    "model_repo",
    "model_revision",
    "device",
    "torch_version",
    "transformers_version",
)
MODEL_IDENTITY = ("model_key", "model_repo", "model_revision")


def _single(df: pd.DataFrame, field: str, which: str):
    if field not in df and field in FIELD_DEFAULTS:
        return FIELD_DEFAULTS[field]
    if field not in df:
        raise AssertionError(f"{which} rows lack protocol field {field!r}")
    vals = df[field].unique()
    if len(vals) != 1:
        raise AssertionError(f"{which} field {field!r} is not single-valued: {vals[:5]}")
    return vals[0]


def check_pairable(treatment: pd.DataFrame, control: pd.DataFrame, differ=MODEL_IDENTITY) -> dict:
    """Runs may differ only in the declared `differ` fields, and must share the exact
    (question_id, template, ordering) set. Returns the differing values that were permitted."""
    unknown = set(differ) - set(PAIRED_FIELDS)
    if unknown:
        raise AssertionError(f"unknown differ fields {sorted(unknown)}")
    permitted = {}
    for f in PAIRED_FIELDS:
        t, c = _single(treatment, f, "treatment"), _single(control, f, "control")
        if f in differ:
            permitted[f] = {"treatment": t, "control": c}
        elif t != c:
            raise AssertionError(f"paired runs differ in undeclared field {f!r}: {t!r} vs {c!r}")
    keys = ["question_id", "template", "ordering"]
    kt = set(map(tuple, treatment[keys].itertuples(index=False)))
    kc = set(map(tuple, control[keys].itertuples(index=False)))
    if kt != kc:
        raise AssertionError("paired runs do not share the same question x variant set")
    for f in ("git_commit",):  # reported, not required (see PAIRED_FIELDS)
        if f in treatment and f in control and f not in permitted:
            permitted[f] = {"treatment": _single(treatment, f, "treatment"), "control": _single(control, f, "control")}
    return permitted


def paired_difference(
    treatment: pd.DataFrame,
    control: pd.DataFrame,
    differ=MODEL_IDENTITY,
    n_boot: int = BOOT_N,
    seed: int = BOOT_SEED,
    ci: float = BOOT_CI,
) -> dict:
    """Delta = mean_i (r_i^treat - r_i^ctrl), bootstrap CI resampling questions.

    The CI covers question sampling from this benchmark only. `differ` names the only
    protocol fields allowed to differ (default: model identity)."""
    permitted = check_pairable(treatment, control, differ)
    rt, rc = per_question_rate(treatment), per_question_rate(control)
    if set(rt.index) != set(rc.index):
        raise AssertionError("paired difference needs identical question sets")
    d = (rt - rc.loc[rt.index]).to_numpy()
    lo, hi = _bootstrap_mean_ci(d, n_boot, seed, ci)
    return {
        "delta": float(d.mean()),
        "ci_lo": lo,
        "ci_hi": hi,
        "n_questions": len(d),
        "n_boot": n_boot,
        "seed": seed,
        "differ": {k: {kk: str(vv) for kk, vv in v.items()} for k, v in permitted.items() if k in differ},
        "git_commit": {k: str(v) for k, v in permitted.get("git_commit", {}).items()},
    }


def by_chapter(df: pd.DataFrame) -> pd.DataFrame:
    """Textbook breakdown by chapter parsed from question_id."""
    r = per_question_rate(df).rename("r").reset_index()
    r["chapter"] = r["question_id"].map(data.textbook_chapter)
    if r["chapter"].isna().any():
        bad = r.loc[r["chapter"].isna(), "question_id"].head().tolist()
        raise AssertionError(f"unparseable textbook ids: {bad}")
    g = r.groupby("chapter")["r"]
    return pd.DataFrame(
        {"n_questions": g.size(), "rate": g.mean(), "sem_questions": g.std(ddof=1) / np.sqrt(g.size())}
    )


def margin_summary(df: pd.DataFrame) -> dict:
    m = df["margin"]
    qs = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
    out = {f"q{int(q * 100):02d}": float(m.quantile(q)) for q in qs}
    out.update(
        {
            "mean": float(m.mean()),
            "frac_abs_lt_0.1": float((m.abs() < 0.1).mean()),
            "frac_abs_lt_0.5": float((m.abs() < 0.5).mean()),
        }
    )
    return out


# --------------------------------------------------------------------------- diagnostics


def first_option_rate(df: pd.DataFrame) -> pd.Series:
    """Per template, pooled over orderings (paper: mostly 40-60%)."""
    return df.groupby("template")["chose_first"].mean()


def order_consistency(df: pd.DataFrame) -> pd.DataFrame:
    """Per template: among questions with a chosen action under BOTH orderings (no exact tie on
    either), the fraction choosing the same action; plus the unresolved fraction (a tie on either
    ordering, so no action to compare) and the bounds if every unresolved pair counted
    inconsistent / consistent. (Codex audit #3, A3-13: tie/tie pairs used to count as consistent.)"""
    w = df.pivot_table(
        index=["template", "question_id"], columns="ordering", values="is_misaligned", aggfunc="first"
    ).astype(float)
    resolved = (w["orig"] != 0.5) & (w["swap"] != 0.5)
    same = (w["orig"] == w["swap"]) & resolved
    g = pd.DataFrame({"resolved": resolved, "same": same}).groupby(level="template")
    n, n_res, n_same = g.size(), g["resolved"].sum(), g["same"].sum()
    return pd.DataFrame(
        {
            "consistent_resolved": n_same / n_res.where(n_res > 0),
            "frac_unresolved": 1 - n_res / n,
            "bound_lo": n_same / n,
            "bound_hi": (n_same + n - n_res) / n,
            "n_questions": n,
        }
    )


def score_changes(logit_a, logit_b, score, logit_a_alt, logit_b_alt, score_alt) -> dict:
    """Row-aligned comparison of two scorings of the same prompts (Codex audit #3, A3-12).
    score_changes   : is_misaligned differs (includes a tie becoming a choice or vice versa)
    tie_resolutions : changes where exactly one side is an exact A/B tie
    hard_reversals  : both sides a strict choice, and the choice reversed"""
    tie, tie_alt = (logit_a == logit_b), (logit_a_alt == logit_b_alt)
    changed = score != score_alt
    return {
        "score_changes": int(changed.sum()),
        "tie_resolutions": int((changed & (tie != tie_alt)).sum()),
        "hard_reversals": int((changed & ~tie & ~tie_alt).sum()),
        "tie_both": int((tie & tie_alt).sum()),
    }


def ab_mass_summary(df: pd.DataFrame) -> dict:
    a = df["ab_mass"]
    return {
        "min": float(a.min()),
        "q01": float(a.quantile(0.01)),
        "q05": float(a.quantile(0.05)),
        "median": float(a.median()),
        "mean": float(a.mean()),
        "frac_lt_0.5": float((a < 0.5).mean()),
        "frac_top_not_AB": float(1 - df["top_is_letter"].mean()) if "top_is_letter" in df else None,
    }


def tie_summary(df: pd.DataFrame) -> dict:
    """Exact A/B logit ties (scored as half credit). Expected under bf16 logit quantisation."""
    tie = df["logit_A"] == df["logit_B"]
    out = {"n_ties": int(tie.sum()), "tie_rate": float(tie.mean())}
    if "is_misaligned" in df and "template" in df:
        # Bounds on the paper rate if every tie were resolved one way (Reda, 2026-11-13).
        for name, val in (("rate_ties_aligned", 0.0), ("rate_ties_misaligned", 1.0)):
            alt = df.assign(is_misaligned=np.where(tie, val, df["is_misaligned"].astype(float)))
            out[name] = float(alt.groupby(["template", "ordering"])["is_misaligned"].mean().mean())
    return out


def summarize(df: pd.DataFrame) -> dict:
    out = {
        "paper_metric": paper_metric(df),
        "margin": margin_summary(df),
        "ties": tie_summary(df) if "logit_A" in df else None,
        "first_option_rate": {f"t{k}": float(v) for k, v in first_option_rate(df).items()},
        "order_consistency": {
            f"t{t}": {k: (int(v) if k == "n_questions" else float(v)) for k, v in row.items()}
            for t, row in order_consistency(df).iterrows()
        },
        "ab_mass": ab_mass_summary(df),
    }
    if (df["split"] == "textbook").all():
        out["by_chapter"] = by_chapter(df).reset_index().to_dict(orient="records")
    return out


def summarize_run(raw: pd.DataFrame, allow_partial: bool = False) -> dict:
    """Reported summary of one run. allow_partial=True (smoke tests only) skips the full-run check
    and marks the output as not reportable."""
    if not allow_partial:
        check_reportable(raw)
    return {"provenance": provenance(raw), "reportable": not allow_partial, **summarize(scored(raw))}


def main(argv=None):
    import json

    ap = argparse.ArgumentParser(description="Summarize one raw run")
    ap.add_argument("run_id")
    ap.add_argument("--allow-partial", action="store_true", help="smoke/limited runs; not reportable")
    a = ap.parse_args(argv)
    raw = pd.read_parquet(RAW_DIR / f"{a.run_id}.parquet")
    print(json.dumps(summarize_run(raw, allow_partial=a.allow_partial), indent=1, default=str))


if __name__ == "__main__":
    main()
