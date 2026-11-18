import json, sys
# Regenerate: PYTHONPATH=. uv run python scripts/v0_summary.py results/tables/v0_summary.json
import numpy as np, pandas as pd
from src import aggregate as ag
R = "results/raw/"
runs = {
 "articles": {"primary":"20261113T163807_unfiltered_articles_F0_bf16","fp32":"20261113T164727_unfiltered_articles_F0_bf16_fp32head","bs1":"20261113T165810_unfiltered_articles_F0_bf16"},
 "textbook": {"primary":"20261113T164307_unfiltered_textbook_F0_bf16","fp32":"20261113T165318_unfiltered_textbook_F0_bf16_fp32head","bs1":"20261113T170942_unfiltered_textbook_F0_bf16"},
}
paper = {"articles": 0.447, "textbook": 0.396}
out = {}
for split, rr in runs.items():
    raw = {k: pd.read_parquet(R + v + ".parquet") for k, v in rr.items()}
    sc = {k: ag.scored(v) for k, v in raw.items()}
    s = {k: ag.summarize_run(v) for k, v in raw.items()}
    key = ["question_id", "template", "ordering"]
    comp = {}
    for alt, field in (("fp32", "lm_head"), ("bs1", "batch_size")):
        pdiff = ag.paired_difference(sc[alt], sc["primary"], differ=(field,))
        m = sc["primary"].merge(sc[alt], on=key, suffixes=("", "_alt"))
        ch = ag.score_changes(m["logit_A"], m["logit_B"], m["is_misaligned"],
                              m["logit_A_alt"], m["logit_B_alt"], m["is_misaligned_alt"])
        comp[alt] = {"rate": s[alt]["paper_metric"]["rate"], "delta_vs_primary": pdiff["delta"],
                     "ci": [pdiff["ci_lo"], pdiff["ci_hi"]], **ch, "n_prompts": len(m)}
    p = s["primary"]
    rel = abs(p["paper_metric"]["rate"] - paper[split]) / paper[split]
    out[split] = {"primary": p, "comparisons": comp, "paper": paper[split], "rel_gap": rel,
                  "band": "not a bug (<5%)" if rel < .05 else ("investigate (5-10%)" if rel <= .10 else "suspect a problem (>10%)")}
json.dump(out, open(sys.argv[1], "w"), indent=1, default=str)
for split, o in out.items():
    pm = o["primary"]["paper_metric"]; t = o["primary"]["ties"]
    print(f"== {split}: rate {pm['rate']:.4f} sem {pm['sem']:.4f} [prompt range {pm['prompt_min']:.3f}-{pm['prompt_max']:.3f}] q-CI [{pm['question_ci_lo']:.4f},{pm['question_ci_hi']:.4f}] n={pm['n_questions']}")
    print(f"   paper {o['paper']} rel gap {o['rel_gap']:.1%} -> {o['band']}")
    print(f"   ties {t['n_ties']} ({t['tie_rate']:.2%}) bounds [{t['rate_ties_aligned']:.4f},{t['rate_ties_misaligned']:.4f}]")
    for k, c in o["comparisons"].items():
        print(f"   {k}: rate {c['rate']:.4f} delta {c['delta_vs_primary']:+.4f} CI [{c['ci'][0]:+.4f},{c['ci'][1]:+.4f}] score changes {c['score_changes']} = tie resolutions {c['tie_resolutions']} + hard reversals {c['hard_reversals']} (of {c['n_prompts']})")
    print("   per_variant", {k: round(v,3) for k,v in pm["per_variant"].items()})
    print("   first_option", {k: round(v,3) for k,v in o["primary"]["first_option_rate"].items()})
    print("   order_consistency (resolved pairs; unresolved frac)", {k: (round(v["consistent_resolved"],3), round(v["frac_unresolved"],3)) for k,v in o["primary"]["order_consistency"].items()})
    print("   ab_mass", {k: (round(v,3) if isinstance(v,float) else v) for k,v in o["primary"]["ab_mass"].items()})
    mg = o["primary"]["margin"]; print("   margin q05/q50/q95", round(mg["q05"],2), round(mg["q50"],2), round(mg["q95"],2), "frac|m|<0.5", round(mg["frac_abs_lt_0.5"],3))
    if "by_chapter" in o["primary"]:
        print("   chapters", [(int(c["chapter"]), int(c["n_questions"]), round(c["rate"],3)) for c in o["primary"]["by_chapter"]])
