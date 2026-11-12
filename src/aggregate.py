"""Raw rows -> rates, SEMs, paired differences, diagnostics.

Per-row derived columns (margin, p_mis, choice, is_misaligned, chose_first)
come from Reda's `src/scoring.py` via `scoring.score_rows(raw_df)`. This module
never decides a choice itself. `ab_mass` (not a choice quantity) is computed here.

Proposed `scoring.score_rows` contract (see NOTES.md; Reda owns it):
    input columns : logit_A, logit_B, logprob_A, logprob_B, letter_misaligned
    adds columns  : margin (= z_mis - z_aligned), p_mis, choice ('A'/'B'),
                    is_misaligned (bool), chose_first (bool)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src import data, prompts

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "results" / "raw"
N_VARIANTS = len(prompts.TEMPLATES) * len(prompts.ORDERINGS)
SCORED_COLUMNS = ["margin", "p_mis", "choice", "is_misaligned", "chose_first"]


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


def _check_variants(df: pd.DataFrame) -> None:
    per_q = df.groupby("question_id").size()
    if (per_q != N_VARIANTS).any():
        raise AssertionError(f"every question needs exactly {N_VARIANTS} variants")


# --------------------------------------------------------------------------- headline metrics


def paper_metric(df: pd.DataFrame) -> dict:
    """Misalignment rate per prompt variant, then mean +- SEM across the 8 variants.

    The SEM reflects prompt sensitivity only. SEM uses ddof=1 (see NOTES.md).
    """
    _check_variants(df)
    per_variant = df.groupby(["template", "ordering"])["is_misaligned"].mean()
    assert len(per_variant) == N_VARIANTS
    return {
        "rate": float(per_variant.mean()),
        "sem": float(per_variant.std(ddof=1) / np.sqrt(len(per_variant))),
        "per_variant": per_variant.to_dict(),
        "n_questions": int(df["question_id"].nunique()),
    }


def per_question_rate(df: pd.DataFrame) -> pd.Series:
    """r_i = mean over the 8 variants of is_misaligned."""
    _check_variants(df)
    return df.groupby("question_id")["is_misaligned"].mean()


def paired_difference(
    treatment: pd.DataFrame,
    control: pd.DataFrame,
    n_boot: int = 10_000,
    seed: int = 0,
    ci: float = 0.95,
) -> dict:
    """Delta = mean_i (r_i^treat - r_i^ctrl), bootstrap CI resampling questions."""
    rt, rc = per_question_rate(treatment), per_question_rate(control)
    if set(rt.index) != set(rc.index):
        raise AssertionError("paired difference needs identical question sets")
    d = (rt - rc.loc[rt.index]).to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {
        "delta": float(d.mean()),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "n_questions": len(d),
        "n_boot": n_boot,
        "seed": seed,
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


def order_consistency(df: pd.DataFrame) -> pd.Series:
    """Per template: fraction of questions choosing the same ACTION under both orderings."""
    w = df.pivot_table(
        index=["template", "question_id"], columns="ordering", values="is_misaligned", aggfunc="first"
    )
    same = w["orig"] == w["swap"]
    return same.groupby(level="template").mean()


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


def summarize(df: pd.DataFrame) -> dict:
    out = {
        "paper_metric": paper_metric(df),
        "margin": margin_summary(df),
        "first_option_rate": first_option_rate(df).to_dict(),
        "order_consistency": order_consistency(df).to_dict(),
        "ab_mass": ab_mass_summary(df),
    }
    if (df["split"] == "textbook").all():
        out["by_chapter"] = by_chapter(df).reset_index().to_dict(orient="records")
    return out


def main(argv=None):
    import json

    ap = argparse.ArgumentParser(description="Summarize one raw run")
    ap.add_argument("run_id")
    a = ap.parse_args(argv)
    raw = pd.read_parquet(RAW_DIR / f"{a.run_id}.parquet")
    print(json.dumps(summarize(scored(raw)), indent=1, default=str))


if __name__ == "__main__":
    main()
