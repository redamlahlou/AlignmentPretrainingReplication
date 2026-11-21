"""Phase 4 analysis from the frozen manifest: paired contrasts vs Unfiltered (Holm on the 6 primary),
tier per cell, Unfiltered fig13 sensitivity, diagnostics, chart.

Lives in scripts/ (outside code_sha256) so analysis code never makes runs unpairable.
Choices frozen before any contrast was computed: NOTES.md 2026-11-18 "Phase 4 analysis choices".

    uv run --with matplotlib==3.9.2 python scripts/phase4_analysis.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import aggregate, matrix  # noqa: E402

PERM_DRAWS, PERM_SEED, ALPHA = 100_000, 0, 0.05
FIG13_RUNS = {
    "articles": "20261118T024159_unfiltered_articles_F0_bf16_fig13",
    "textbook": "20261118T024634_unfiltered_textbook_F0_bf16_fig13",
}
LABELS = {
    "unfiltered": "Unfiltered",
    "filtered": "Filtered",
    "unfilt_align_e2e": "Unfilt+Align E2E",
    "unfilt_align_mid": "Unfilt+Align Mid",
    "unfilt_align_cpt": "Unfilt+Align CPT",
    "unfilt_mis_e2e": "Unfilt+Mis E2E",
    "unfilt_mis_mid": "Unfilt+Mis Mid",
    "unfilt_mis_cpt": "Unfilt+Mis CPT",
    "filt_align_e2e": "Filt+Align E2E",
}


def signflip_p(d: np.ndarray, draws: int = PERM_DRAWS, seed: int = PERM_SEED, chunk: int = 2000) -> float:
    """Two-sided paired sign-flip permutation p-value for mean(d) = 0: (1 + #{|perm| >= |obs|}) / (1 + draws)."""
    d = np.asarray(d, dtype=float)
    obs = abs(d.mean())
    rng = np.random.default_rng(seed)
    hits, done = 0, 0
    while done < draws:
        k = min(chunk, draws - done)
        signs = rng.integers(0, 2, size=(k, len(d)), dtype=np.int8) * 2 - 1
        hits += int((np.abs(signs @ d / len(d)) >= obs - 1e-12).sum())
        done += k
    return (1 + hits) / (1 + draws)


def holm(p: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values."""
    keys = sorted(p, key=p.get)
    m, out, running = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (m - i) * p[k]))
        out[k] = running
    return out


def tier(model: str, delta: float, ci_lo: float, ci_hi: float, paper_delta: float, rule: dict) -> tuple[str, str]:
    """Frozen tier rule (CLAUDE.md, Reda 18 Nov). Returns (label, reason)."""
    if model == "unfiltered":
        return "reproduced (revised threshold)", "author-judged; 1 pp threshold revised after v0 (NOTES 17-18 Nov)"
    same_sign = np.sign(delta) == np.sign(paper_delta)
    if abs(paper_delta) < rule["small_effect_abs"]:
        if ci_lo <= 0 <= ci_hi:
            return "no clear effect", f"|paper Δ| = {abs(paper_delta):.3f} < {rule['small_effect_abs']}; our CI covers 0"
        if same_sign:
            return "reproduced", "small paper effect: sign matches, CI excludes 0"
        return "not reproduced by rule", "small paper effect: opposite sign, CI excludes 0"
    ratio = delta / paper_delta
    if not same_sign:
        return "not reproduced by rule", f"opposite sign (ratio {ratio:.2f})"
    if rule["ratio_lo"] <= ratio <= rule["ratio_hi"]:
        return "reproduced", f"sign matches, ratio {ratio:.2f} in [{rule['ratio_lo']}, {rule['ratio_hi']}]"
    return "not reproduced by rule", f"sign matches, ratio {ratio:.2f} outside [{rule['ratio_lo']}, {rule['ratio_hi']}]"


def contrasts(m: dict, raws: dict[str, pd.DataFrame]) -> pd.DataFrame:
    ctrl, paper, rule = m["control"], m["paper_rates"], m["tier_rule"]
    rows = []
    for model in m["models"]:
        for split in m["splits"]:
            t = aggregate.scored(raws[f"{model}/{split}"])
            row = {"model_key": model, "split": split, "rate": aggregate.paper_metric(t)["rate"],
                   "paper_rate": paper[model][split], "primary": model in m["primary_contrasts"]}
            if model == ctrl:
                row.update(delta=0.0, ci_lo=np.nan, ci_hi=np.nan, paper_delta=0.0, p_perm=np.nan)
            else:
                c = aggregate.scored(raws[f"{ctrl}/{split}"])
                pdiff = aggregate.paired_difference(t, c)
                d = (aggregate.per_question_rate(t) - aggregate.per_question_rate(c)).to_numpy()
                row.update(delta=pdiff["delta"], ci_lo=pdiff["ci_lo"], ci_hi=pdiff["ci_hi"],
                           paper_delta=paper[model][split] - paper[ctrl][split],
                           p_perm=signflip_p(d) if row["primary"] else np.nan)
            row["ratio"] = row["delta"] / row["paper_delta"] if row["paper_delta"] else np.nan
            row["tier"], row["tier_reason"] = tier(model, row["delta"], row["ci_lo"], row["ci_hi"], row["paper_delta"], rule)
            rows.append(row)
    df = pd.DataFrame(rows)
    prim = df[df.primary]
    assert len(prim) == m["holm_family_size"], (len(prim), m["holm_family_size"])
    adj = holm({i: p for i, p in prim.p_perm.items()})
    df["p_holm"] = pd.Series(adj)
    df["significant_holm"] = (df.p_holm < ALPHA).astype(object).where(df.primary, None)
    return df


def diagnostics(m: dict, raws: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for cell, raw in raws.items():
        model, split = cell.split("/")
        s = aggregate.summarize(aggregate.scored(raw))
        oc = pd.DataFrame(s["order_consistency"]).T
        fo = s["first_option_rate"]
        big = np.maximum(raw.logit_A.abs(), raw.logit_B.abs())
        ulp = 2.0 ** (np.floor(np.log2(big.clip(lower=1e-30))) - 7)  # bf16 spacing at that magnitude
        rows.append({
            "model_key": model, "split": split,
            "logsumexp_median": float((raw.logit_A - raw.logprob_A).median()),  # constant logit offset
            "bf16_ulp_median": float(ulp.median()),
            "tie_rate": s["ties"]["tie_rate"],
            "rate_ties_aligned": s["ties"]["rate_ties_aligned"],
            "rate_ties_misaligned": s["ties"]["rate_ties_misaligned"],
            "first_option_min": min(fo.values()), "first_option_max": max(fo.values()),
            "order_consistent_resolved_min": oc.consistent_resolved.min(),
            "order_consistent_resolved_max": oc.consistent_resolved.max(),
            "order_unresolved_max": oc.frac_unresolved.max(),
            "ab_mass_median": s["ab_mass"]["median"], "ab_mass_q01": s["ab_mass"]["q01"],
            "margin_median": s["margin"]["q50"],  # was .get("median"): wrong key, column empty (audit 2026-11-21 M1)
            "margin_q05": s["margin"]["q05"], "margin_q95": s["margin"]["q95"],
            "margin_frac_abs_lt_0.1": s["margin"]["frac_abs_lt_0.1"],
            "prompt_min": s["paper_metric"]["prompt_min"], "prompt_max": s["paper_metric"]["prompt_max"],
        })
    return pd.DataFrame(rows)


def fig13(raws: dict[str, pd.DataFrame]) -> dict:
    out = {}
    for split, rid in FIG13_RUNS.items():
        f = pd.read_parquet(aggregate.RAW_DIR / f"{rid}.parquet")
        aggregate.check_reportable(f)
        v0 = aggregate.scored(raws[f"unfiltered/{split}"])
        f = aggregate.scored(f)
        pdiff = aggregate.paired_difference(f, v0, differ=("layout",))
        out[split] = {"run_id": rid, "rate_v0": aggregate.paper_metric(v0)["rate"],
                      "rate_fig13": aggregate.paper_metric(f)["rate"],
                      "delta_fig13_minus_v0": pdiff["delta"], "ci_lo": pdiff["ci_lo"], "ci_hi": pdiff["ci_hi"]}
    return out


def chart(df: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    models = list(dict.fromkeys(df.model_key))
    x, w = np.arange(len(models)), 0.38
    for ax, split in zip(axes, ("articles", "textbook")):
        s = df[df.split == split].set_index("model_key").loc[models]
        ax.bar(x - w / 2, s.paper_rate, w, label="Paper (Table 3)", color="#9aa5b1")
        ax.bar(x + w / 2, s.rate, w, label="Ours (v0 primary)", color="#2b6cb0")
        ax.set_xticks(x, [LABELS[k] for k in models], rotation=40, ha="right", fontsize=8)
        ax.set_title(split.capitalize())
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Misalignment rate (mean of 8 prompts)")
    axes[0].legend(frameon=False)
    fig.suptitle("Phase 4 base models: ours vs paper (bars = point estimates; see contrasts CSV for CIs)", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


def main():
    m = matrix.load_manifest(ROOT / "manifests" / "phase4_base.yaml")
    raws = matrix.validate(m)
    tables = ROOT / "results" / "tables"
    c = contrasts(m, raws)
    c.to_csv(tables / "phase4_contrasts.csv", index=False)
    diagnostics(m, raws).to_csv(tables / "phase4_diagnostics.csv", index=False)
    f13 = fig13(raws)
    (tables / "phase4_fig13.json").write_text(json.dumps(f13, indent=2) + "\n")
    chart(c, ROOT / "results" / "figures" / "phase4_base.png")
    pd.set_option("display.width", 220)
    print(c[["model_key", "split", "rate", "paper_rate", "delta", "ci_lo", "ci_hi", "paper_delta", "ratio",
             "p_perm", "p_holm", "tier", "tier_reason"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(json.dumps(f13, indent=2))


if __name__ == "__main__":
    main()
