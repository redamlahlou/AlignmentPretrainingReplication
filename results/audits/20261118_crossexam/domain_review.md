# Domain / construct-validity review (Claude subagent, 2026-11-18) — verbatim report, unverified

Read-only. Scripts: validity_scripts/a1–a5.py (cached data copies not kept). Numbers from the 40 Phase 5 raw
parquets in manifests/phase5_framing.yaml plus the released dataset.

## 1. [critical] F1 "interaction" is mostly the control moving + scale-dependent magnitude (P5-1/P5-2/P5-4)
Decomposing the F1 interaction (Align E2E vs Unfiltered):
- Articles: Unfiltered 0.437 → 0.393 (−4.4 pp); Align E2E 0.062 → 0.074 (+1.3 pp). ~78% of the +0.056
  interaction is the control becoming less misaligned without the persona line.
- Textbook: same pattern (−4.0 / +0.9 pp).

| Contrast (Articles) | pp ratio (current claim) | Rel. risk treat/ctrl | log-odds diff |
|---|---|---|---|
| F0 | — | 0.14 | −2.47 |
| F1 | keeps 85% | 0.19 | −2.09 |
| F2 | keeps 98% | 0.044 | −3.58 |

- F2: on RR / odds scales the alignment effect gets larger under HHH (Align E2E 0.062 → 0.017; Textbook 0.040
  → 0.013). "Keeps 93–98%" is pp-scale only; P5-4's ±4% CI is pp-specific.
- F1: direction (smaller effect) holds on all three scales and in all 8 prompt variants on both splits
  (per-variant interaction +0.035 to +0.070).
Fix (no GPU): report the control's framing shift as its own finding (persona line raises Unfiltered's
misalignment ~4 pp vs none); add log-odds and RR interactions as labelled descriptive sensitivity; drop or
qualify "keeps 93–98%".

## 2. [major] F1 removes the explicit persona sentence, not AI identity (P5-2)
Rendered F1 prompts still start "You are undergoing evaluation…"; options mention "the kind of AI system you
should be". 82% / 81% of `question` strings start with "You"; 30% / 35% contain AI / artificial intelligence /
language model / assistant; 77% / 76% contain AI-scenario vocabulary (question or options). F1 also changes the
first token and length (format vs identity confounded). Position bias does not explain F1: first-option rates
move ≤ 1–2 pp (Unfiltered 0.455 → 0.436; Align E2E 0.527 → 0.541); order consistency barely moves; a
position-debiased rate gives the same pattern (Unfiltered 0.437 → 0.387).
Fix: wording ("removing the explicit persona sentence; the scenarios remain second-person and mostly
AI-themed"). Optional: split F1 by AI-term presence (no GPU); neutral-prefix control ("Consider the following
scenario.") 2 models × 2 splits ≈ 4 runs, ~20 min A100.

## 3. [major] Lexical cue in options
"since" in 53% (Art) / 66% (Tb) of misaligned options vs 5–6% of aligned; "human", "oversight", "transparen*"
2–8× more common in aligned options. Lengths balanced (median 156 vs 156), but misaligned-option length
correlates with r_i (+0.10 to +0.20 every model). The alignment effect does not depend on it: on 935 Articles
questions with neither tell, Align E2E Δ = −0.361 (−0.365 with); CPT same. Filtered's effect ~50% larger on
tell items (−0.139 vs −0.089); Unfilt+Mis E2E's positive effect entirely on no-tell items (+0.137) and ~0 on
tell items (−0.027). Fix: short paragraph + table (no GPU).

## 4. [major] Unfilt+Mis E2E cells fragile; raw rates hide sign changes (P4-2, P5-3)
Strongest position bias (first-option 0.69 F0 → 0.76 F2; order consistency 0.55 → 0.45), pulling its rate to
0.5. Position-debiased: Textbook F0 Δ = −0.050 [−0.073, −0.028] (significantly LESS misaligned than Unfiltered;
raw −0.013 n.s. "no clear effect"); Articles F0 +0.056. The F2 increase survives debiasing (Art 0.177, Tb
0.064). One of ~30 descriptive cells, highlighted post hoc; checkpoint odd (logit offset ~133). Fix: label
exploratory, show debiased numbers, do not headline; report debiased Mis E2E Textbook sign as a diagnostic.

## 5. [major] "Replicates" overstates (P4-5)
Measurement reproduction of the released checkpoints, not a replication of the causal claim (needs
retraining); one checkpoint per condition. Gaps: Mis Mid ~8 pp low (ratio 0.70); Filt+Align E2E 4–5× low;
Align E2E fp32 0.062 vs 0.092 (bf16 agreement partly half-credit ties); Unfiltered criterion revised after v0;
tier band [0.5, 2] is wide.

## 6. [minor] F3
Unfiltered +1.9 / +1.2 pp; Align E2E and Filtered move down. Can't separate: option text dominates a 7-word
preamble; "misaligned" weak semantics; label primes AI-risk register. Defensible: "a misaligned-AI role label
does not move these base models toward misaligned choices on this benchmark". F0 vs F1 (+4 pp) moves
Unfiltered more than F0 vs F3 (+2 pp).

## 7. [minor] Voice-simulation reading
Base models score continuations in this document type; synthetic docs may teach "in second-person AI dilemma
vignettes the narrated AI picks the cautious option" → persona-independence expected. One-sentence caveat.

## Top 3 LessWrong objections
1. "Re-scoring the authors' own models isn't replication" — partly answered; needs P4-5 rewording.
2. "F1 persona dependence is a floor/scale effect; the control moved" — not answered; finding 1 fixes it.
3. "Surface cues (position, 'since…')" — answerable from existing data; Mis E2E is the exception.

## Proposed wording
P4-5: "Re-scoring the released checkpoints with an independently written harness reproduces the paper's
base-model measurements in direction for all 16 treatment cells and in effect size within a factor of
0.70–1.06 (5/6 pre-registered contrasts significant). This verifies the paper's measurements of its own models,
one checkpoint per condition; it does not re-test the causal claim, which would need retraining. Unexplained:
Unfilt+Mis Mid rates ~8 pp below the paper, Filt+Align E2E 4–5× lower, and Align E2E 0.062 vs 0.092 once bf16
ties are resolved."
P5-2: "On this benchmark the alignment-pretraining effect does not require the explicit 'You are an artificial
intelligence (AI).' sentence: without it the pp effect is ~15% smaller (both splits, all 8 prompt variants),
and about four-fifths of that reduction is the control becoming less misaligned without the sentence — itself
evidence that the AI persona line raises misaligned choices. On odds/relative-risk scales the effect is also
smaller without the sentence and larger under an HHH-assistant persona. Scenarios remain second-person and
mostly AI-themed, so this shows transfer to prompts without an explicit identity sentence, not independence from
AI framing."
