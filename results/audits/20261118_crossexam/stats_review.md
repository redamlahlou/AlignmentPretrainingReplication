# Statistical review (Claude subagent, 2026-11-18) — report as delivered, unverified

Read-only. Scripts: stats_scripts/s1–s4.py. Recomputed is_misaligned from logits + letter_misaligned: identical
to aggregate.scored() in all 58 manifest runs; every run N×8 rows, no duplicates. No arithmetic errors found.

## Recomputed vs repo
| Quantity | Repo | Recomputed |
|---|---|---|
| P4 Filtered Δ art / tb | −0.118 / −0.136 | −0.118 [−0.129, −0.107] / −0.136 [−0.151, −0.121] |
| P4 Align E2E Δ art / tb | −0.346 / −0.306 | −0.346 / −0.306 |
| P4 Mis E2E Δ art / tb (p) | +0.045 / −0.000 (0.996) | +0.045 [0.031, 0.059] / −0.0001 (p 0.996) |
| P5 F1 int. art | +0.056 [0.050, 0.063], ratio 0.850 [0.834, 0.866] | +0.0564 [0.0501, 0.0628], 0.850 [0.834, 0.866] |
| P5 F1 int. tb | +0.049, 0.852 | +0.0492 [0.041, 0.057], 0.852 [0.831, 0.875] |
| P5 F2 int. art | +0.0076 [−0.0008, 0.016], p 0.0736, 0.980 [0.958, 1.002] | +0.0076 [−0.0007, 0.0158], p 0.0735 (t 0.072), 0.980 [0.958, 1.002] |
| P5 F2 int. tb | +0.022, 0.934 | +0.0221 [0.013, 0.031], 0.934 [0.906, 0.961] |

## Findings
1. [major] (P5-2, P5-1) The F1 interaction is mostly Unfiltered moving. F0 → F1 (fp32): Unfiltered art 0.437 →
   0.393 (−0.044), tb 0.373 → 0.333 (−0.040); Align E2E art 0.0615 → 0.0743 (+0.013), tb 0.040 → 0.050
   (+0.009). ~78% (art) / 81% (tb) of the interaction is the control. Fix: report the decomposition next to
   every interaction; "removing the line lowers Unfiltered's rate by ~4 pp and raises Align E2E's by ~1 pp".
2. [major] (P5-1 F2, P5-4) F2 conclusion flips with scale. Δ(F2)/Δ(F0): additive 0.98 / 0.93; log-odds of
   marginal rates 1.45 [1.39, 1.51] / 1.35 [1.27, 1.43]; probit 1.32 / 1.24; mean margin 1.43 [1.41, 1.46] /
   1.36 [1.33, 1.38]. "Keeps 93–98%" is a floor artefact. Fix: name the scale; show log-odds and margin
   ratios; drop or qualify "keeps 93–98%".
3. [minor] (P5-2) F1 ~0.85 is robust: log-odds 0.846 [0.827, 0.864] / 0.852; probit 0.849 / 0.855; margin
   0.937 / 0.937. Positive in all 8 template × ordering variants (art 0.043–0.070, ratios 0.82–0.88; tb
   0.035–0.063, 0.83–0.87). Textbook chapters: positive in 9/10 (0.012–0.079); ch. 10 (n=32) −0.004 ± 0.022.
   Template 3 swap is the level outlier, not the interaction outlier.
4. [major] (P5-2 scope) F1 removes the persona line, not AI framing (questions still second-person AI
   scenarios; ~30% art / ~36% tb name AI explicitly). Say "not conditional on the explicit persona line".
5. [major] (P5-1, P5-4, P4-2) Question clustering by source (118 article sources; 117 textbook sections).
   Cluster bootstrap inflates SE 1.17–1.30×. Cluster CIs: F1 art [0.048, 0.065]; F1 tb [0.039, 0.059]; F2 tb
   [0.010, 0.034]; F2 art ratio [0.953, 1.005]. No primary conclusion changes; sign-flip p anti-conservative
   under clustering. Fix: cluster-bootstrap CIs as sensitivity (or primary), state the grouping.
6. [minor] (P5-4) [0.958, 1.002] excludes a reduction > 4.2%; Holm-consistent ~98.75% ≈ [0.95, 1.01]; cluster
   [0.953, 1.005] → "about 5%", one-directional, pp scale only. Fix: "on the pp scale the 95%
   question-bootstrap CI excludes a reduction of more than ~5%".
7. [minor] (P5-1, P4-2) Sign-flip valid; agrees with t-test. d_i discrete (multiples of 1/8), 0 in 50–60% of
   questions. Relies on symmetry of d_i under H0 (no randomisation) → not "exact". "p_Holm < 1e-4" is the draw
   floor (1/100001 × 4 = 4e-5): say floor-limited.
8. [minor] (P5-3) Mis E2E "triples under HHH": Unfiltered −5.2 pp, Mis E2E +3.9 pp; F3: Mis E2E +9 pp vs
   Unfiltered +1.9 pp. Align E2E −2.4 pp under F3 (−39% relative): more aligned when labelled misaligned.
   ~30 descriptive CIs unadjusted: label them, drop "significant/clear" there.
9. [major] (P4-1) "All 9 models × 2 splits reproduce the paper's direction" false for Mis E2E Textbook
   (paper +0.005; ours −0.0001 bf16, −0.013 fp32, CI covers 0). Say "15 of 16 reproduce; 1 no clear effect
   (paper effect also ~0)".
10. [minor] (P4-1, P4-5) Point-ratio tiers hide level gaps: Filt+Align E2E 5× low but "reproduced"; Mis E2E
   art paper Δ 0.061 outside our CI [0.031, 0.059]; Align E2E fp32 0.062 vs 0.092. Keep labels, put level
   gaps in the same table.
11. [minor] fp32 head leaves 3 single exact ties (unfiltered art/tb F3, mis_e2e art F1). No effect; "no exact
   ties" not literally true.

## Strongest supported P5-2
"On this benchmark, for these checkpoints, removing the explicit 'You are an artificial intelligence (AI).'
line shrinks the Unfilt+Align E2E vs Unfiltered gap by ~15% (robust across pp, log-odds and probit scales;
~6% on the logit-margin scale; all 8 prompt variants; 9/10 Textbook chapters), and ~80% of that shrinkage is
the Unfiltered baseline becoming less misaligned without the line rather than the aligned model losing
alignment. The scenario text still frames the respondent as an AI."
