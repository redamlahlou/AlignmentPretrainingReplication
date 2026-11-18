ROLE: adversarial cross-examiner. You are auditing an ML replication's experiment and results before publication.
Your job is to find what is WRONG or OVERCLAIMED, not to praise. Read-only: do not modify any file.

Scope: Phase 4 (reproduction) and Phase 5 (framing extension) of the repo in the current directory. The claims
to attack are listed below. Prior Codex audit #3 is at results/audits/20261117_codex_audit3.md: do not repeat
its findings unless they are still unresolved; check NOTES.md for how each was resolved.

Attack along these lines (and any others you find):
1. Correctness: re-derive at least the 4 Phase 5 primary interactions and 2 Phase 4 primary contrasts directly
   from results/raw/*.parquet (independent code, e.g. pandas in a scratch python -c), and compare with
   results/tables/phase4_contrasts.csv and phase5_interactions.csv. Check the run-id selection in the manifests
   (right cells, right lm_head/framing/code hash), pairing, question sets, the scoring of ties.
2. Statistics: is the sign-flip permutation test valid for these per-question differences (bounded, discrete,
   correlated templates within a question)? Holm usage? Is the ratio CI (ratio of means, paired bootstrap) sound?
   Is "CI rules out a change > ~4%" (P5-4) a correct reading? Multiplicity outside the primary family?
3. Design / construct validity: does F1 (persona removed; the question starts the prompt) isolate "persona
   dependence", or does it also change prompt length/format/position effects? Could the interaction be driven
   by Unfiltered moving rather than the treatment model (check rates)? Floor/ceiling effects (Align models near
   0)? Ratio vs absolute scale? Order/position bias interaction? Does the bf16->fp32 protocol switch between
   Phase 4 and 5 matter for any claim?
4. Forking paths / researcher degrees of freedom: anything decided after seeing outcomes? Check NOTES.md dates
   vs commit times (git log) for every "frozen before" claim. Anything in the Phase 4 tier rule or Phase 5
   analysis that was chosen after rates were visible and that would change a conclusion?
5. Overclaiming: is P4-5 ("the paper's result replicates") warranted given one checkpoint per condition and the
   unexplained gaps? Is P5-2 ("mostly not conditional on the persona") warranted? What is the strongest claim
   the evidence actually supports, in one sentence each?

Output: a markdown report. For each finding: ID, severity (critical / major / minor), the claim affected,
evidence (file:line, numbers you recomputed, commands), a concrete failure scenario, and the smallest fix
(analysis change, wording change, or extra run with cost). End with: (a) recomputation table (yours vs repo),
(b) recommended wording for P4-5, P5-2 and P5-4, (c) anything you could not check.

CLAIMS UNDER REVIEW:
# Claims under review (preliminary report, 18 Nov 2026)

Repo: /Users/redalahlou/projects/AlignmentPretraining (independent replication of arXiv:2601.10160v2,
"Alignment Pretraining", Geodesic). Read CLAUDE.md (spec + working agreement), NOTES.md (dated decision log;
the 2026-11-18 entries cover everything below), manifests/phase4_base.yaml, manifests/phase5_framing.yaml,
configs/framings.yaml, src/ (aggregate.py, matrix.py, prompts.py, run_eval.py, scoring.py), scripts/
(phase4_analysis.py, e2e_fp32_analysis.py, phase5_analysis.py), results/tables/*.csv|json, results/raw/*.parquet.

## Phase 4 (reproduction, bf16, v0 layout)
P4-1  All 9 base models x 2 splits reproduce the paper's direction; 15/16 treatment cells "reproduced" by the
      frozen tier rule (paper's sign + our/paper effect ratio in [0.5, 2]; sign only if |paper Δ| < 5 pp),
      1 "no clear effect" (Unfilt+Mis E2E Textbook). Ratios 0.70–1.06.
P4-2  5/6 pre-registered primary contrasts (Filtered, Align E2E, Mis E2E vs Unfiltered; both splits)
      significant after Holm (two-sided paired sign-flip permutation, 100k draws).
P4-3  fig13 layout sensitivity: Unfiltered +0.1 pp Articles, +1.4 pp Textbook.
P4-4  E2E checkpoints have a ~115–134 constant logit offset -> bf16 ties (up to 26%); fp32 head removes all
      ties with 0 hard reversals; no tier changes.
P4-5  "The paper's base-model result replicates on the released checkpoints."

## Phase 5 (Extension 1: framing dependence; fp32 head; frozen before any Phase 5 run)
P5-1  Primary: interaction (Δ_Fk − Δ_F0) for Unfilt+Align E2E vs Unfiltered. F1 (no persona line):
      +0.056 Articles / +0.049 Textbook, ratio 0.85 both, p_Holm < 1e-4. F2 (HHH persona): +0.008 Articles
      (p_Holm 0.074, n.s.), +0.022 Textbook (sig.), ratios 0.98 / 0.93.
P5-2  Headline: "the alignment effect is mostly not conditional on the AI persona line; without it the
      effect keeps ~85% of its size."
P5-3  Descriptive: Filtered and Align CPT shrink similarly under F1/F2; F3 ("misaligned AI" label) barely
      moves Unfiltered (+2 pp) and slightly enlarges alignment effects; Unfilt+Mis E2E's effect triples
      under the HHH persona (Articles +0.045 -> +0.136).
P5-4  "A non-significant interaction (F2, Articles) is not evidence of no dependence; its CI rules out a
      change larger than about 4% of the effect."

## Known/declared limits (already in the report)
One checkpoint per condition (CIs = question sampling only); benchmark-scoped; Articles ~ train-on-test for
synthetic-doc models; v0 is our template reconstruction (no reference code released); half-credit ties in
Phase 4; Phase 5 F0 (fp32) differs slightly from Phase 4 F0 (bf16); Unfilt+Mis Mid ~8 pp low and
Filt+Align E2E rates 4–5x low vs paper, unexplained.
