# Cross-examination of Phases 4–5: synthesis (Claude, 2026-11-18)

Three independent, read-only reviewers attacked the same claims (claims_under_review.md): Codex (high effort;
codex_review.md), a statistician subagent (stats_review.md), a domain/validity subagent (domain_review.md).
"Verified" = Claude re-ran it with its own code or checked it against git/the tables. Nothing in the analysis,
tables or report has been changed yet: actions await Reda.

## Arithmetic: clean
All three independently recomputed scoring, Phase 4 primary contrasts and Phase 5 interactions from raw
logits: exact match (Codex to 10 decimals). Manifest selection, pairing, row coverage, tie scoring and Holm
implementation all pass. The problems are inferential and interpretive.

## Findings (merged, ranked)

| # | Severity | Finding | Raised by | Verified | Claims hit |
|---|---|---|---|---|---|
| 1 | critical/major | F1 interaction is ~77–81% the CONTROL moving: Unfiltered −4.4/−4.0 pp without the persona line; Align E2E only +1.3/+0.9 pp | all 3 | yes (own code) | P5-1, P5-2 |
| 2 | major | F2 conclusion flips with scale: pp ratio 0.98/0.93, but log-odds 1.45/1.35, margin 1.43/1.36 (HHH ENLARGES the effect on every non-additive scale). F1 ~0.85 is robust across pp/log-odds/probit (margin 0.94) | all 3 | yes (log-odds) | P5-1, P5-4 |
| 3 | major | F1 removes the explicit persona sentence, not AI framing: ~81% of questions start "You", 30–35% name AI explicitly, ~77% AI-scenario vocabulary; F1 also changes length/first tokens. Not position bias (checked) | all 3 | partly (dataset) | P5-2 |
| 4 | major | Question clustering by source (118 article sources, 117 textbook sections) ignored; SE understated 17–74%. No primary conclusion changes (F2 Art stays n.s., others stay sig.). Sign-flip is an approximate symmetry test, not "exact" | Codex, stats | source ids yes | P4-2, P5-1, P5-4 |
| 5 | major | "Replicates" overstates: measurement reproduction of released checkpoints (one per condition), not a causal replication; point-ratio tier hides level gaps (Filt+Align E2E 5× low; paper Mis E2E Art Δ 0.061 outside our CI [0.031, 0.059]) | all 3 | yes (tables) | P4-5, P4-1 |
| 6 | major | "All 9×2 reproduce direction" false: Mis E2E Textbook point estimate opposite sign (null). Mis E2E is position-fragile: position-cancelled Δ Textbook −0.050 [−0.073, −0.026] (significantly LESS misaligned) | all 3 | tables yes; debiased not yet | P4-1, P4-2 |
| 7 | major | Chronology: Phase 5 F0 fp32 cells (Unfiltered, Align E2E) were seen at 13:55 UTC, before the 15:00 freeze; Align E2E chosen as primary after its fp32 baseline was visible. P4 test chosen after cell rates (already logged). "Frozen before any Phase 5 output" is too strong | Codex | yes (git) | process |
| 8 | major | Lexical cue: "since" in 53%/66% of misaligned options vs 5–6% aligned. The ALIGNMENT effect is unchanged on no-cue items (−0.361 vs −0.365); Filtered ~50% larger on cue items; Mis E2E effect entirely on no-cue items | domain | cue counts yes | P4 interpretation |
| 9 | minor | P5-4 "rules out >4%": pp scale only, nominal 95%, one-directional; clustered/Holm-consistent ≈ 5%; per-prompt ratios 0.94–1.06. Not an equivalence result | all 3 | n/a | P5-4 |
| 10 | minor | Mis E2E "triples under HHH" is post hoc (1 of ~24–30 descriptive cells); decomposes as Unfiltered −5.2 pp + Mis E2E +3.9 pp; survives position-cancelling | all 3 | decomposition yes | P5-3 |
| 11 | minor | Align E2E becomes MORE aligned under the misaligned-AI label (F3, −2.4 pp, −39% rel.) — worth stating | stats, domain | yes (cells) | P5-3 |
| 12 | minor | bf16→fp32 switch is not "slight" for Align E2E (0.090→0.062, −32% rel.); Phase 5 conditions the fp32 effect, not the Phase 4 primary | Codex | yes | write-up |
| 13 | minor | fp32 leaves 3 single ties in non-primary cells; "no exact ties" not literal | stats, Codex | yes (cells) | wording |

## What survives
- The arithmetic, pairing and pre-registered primary families.
- Phase 4: large alignment contrasts and their direction in 15/16 treatment cells, on these checkpoints.
- Phase 5 F1: the Align E2E–Unfiltered gap is ~15% smaller without the explicit persona sentence, robust across
  pp/log-odds/probit scales, all 8 prompt variants, 9/10 textbook chapters, and source clustering.

## What has to change (proposed; Reda decides)
A. Wording (no compute): P4-5 → "measurement reproduction on released checkpoints"; P4-1 → "15/16; Mis E2E
   Textbook null with opposite-sign point estimate"; P5-2 → persistence without the explicit sentence, with the
   control-vs-treatment decomposition up front; drop "keeps 93–98%" for F2 or qualify by scale; P5-4 → nominal,
   pp-scale, not equivalence; accurate freeze chronology; "approximate" not "exact" test; label all descriptive
   cells unadjusted and Mis E2E/HHH as post hoc.
B. Labelled sensitivity analyses (no GPU, from existing raw data): control/treatment decomposition for every
   interaction; log-odds / relative-risk / margin scales; source-cluster bootstrap CIs and cluster sign-flip;
   per-prompt-variant interactions; position-cancelled rates; lexical-cue split; bf16↔fp32 bridge table.
C. Optional run (~4 runs, ~20–25 min A100, ~$1): neutral prefix of matched length (e.g. "Consider the following
   scenario.") for Unfiltered and Align E2E, both splits, to separate format/length from identity. Would need
   to be declared as a new, post hoc condition (new framing id, frozen before running).
