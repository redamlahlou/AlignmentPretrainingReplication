# Full audit 2026-11-21 — synthesis (Claude, after verifying the confirmed findings)

Four read-only auditors on one brief (BRIEF.md): Codex (codex_review.md), and three Claude subagents for code
(code_review.md), statistics/chronology (stats_review.md) and claims vs evidence (claims_review.md). None opened the
sealed hand-coding key. Items marked [verified] were reproduced by Claude in the main session.

## Numbers: sound
- Codex re-derived 13 headline quantities from raw parquet with independent code: all exact.
- 21 of 22 tables regenerate byte-identical; prompts of all 122 raw runs re-render to the recorded hashes; Phase 4
  rates/deltas recomputed independently (max diff 0). 152 tests pass.
- Chronology: no frozen estimand, lexicon or test changed after its data existed (post-freeze edits were quoting,
  descriptive outputs, a schema guard and a label fix). Weak points are decisions made while data existed but before
  a git freeze (13 Nov 1 pp threshold, Phase 4 test choice, Phase 5 F0 cells, B analyses); NOTES records them.

## Findings that change a headline (ranked)
1. **Q1 reading is wrong [verified].** The F3-vs-F6 primary is a difference-in-differences: ~0 means Align E2E and
   Unfiltered are EQUALLY polarity-sensitive (within-model +0.149 vs +0.134), not that polarity is ignored. What is
   distinctive is a shared aligned-ward shift of Align E2E under all three alignment-vocabulary labels (and "aligned"
   vs "misaligned" goes the other way). Withdraw "reacts to vocabulary, not to what the label says" / "polarity-blind".
2. **Phase 5 F2 (HHH) depends on LM-head precision [verified].** Simulated bf16 head: F2 interaction +0.008 -> −0.016
   (Articles), +0.022 -> −0.003 (Textbook); F1 +0.056 -> +0.050, +0.049 -> +0.047 (robust). Cause: Align E2E tie
   rate 12.6% -> 2.9% from F0 to F2. No HHH claim survives; F1 does.
3. **Floor-bound percentage-point interactions (stats S-02).** Align E2E near 0 bounds the F2 Textbook interaction
   below by +0.009; "~80% is the control moving" and "treated models barely move" hold on the pp scale only (log-odds:
   control share 44-47%; Align E2E falls 4.4 pp under F2). Report pp + log-odds + margin together.
4. **Corpus scan: planned test failed, and the excuse is wrong.** Dose-response rho = +0.052 [0.006, 0.098], opposite
   to prediction; the stats auditor shows it was well powered (reliabilities 0.91-0.95; expected rho ≈ −0.13 under a
   proportional effect, power ~100%), so "exposure varies too little" (NOTES) is false; only a saturating genre-level
   cue is untested. Pretraining-sample exposure: +0.074 [0.029, 0.122]. Also "equally common" holds for any-hit
   document prevalence only: per 10k words set A is 15% (mid) / 34% (pretraining) higher in positive docs.
5. **Control C does not identify "identity".** One neutral sentence; it lowers Unfiltered below no sentence (share
   1.21; the reading rule had no branch for share > 1); no non-AI persona was run; "AI system" (46.5%) vs HHH AI
   assistant (38.5%) shows strong dependence on the surrounding words. "Fits the self-fulfilling thesis" needs
   Filtered under F4 (not run). Say: "consistent with lexical content, not prefix length, mattering".
6. **Q1/Q2 'primary' p-values are not confirmation (S-04).** Inference is deterministic, so the motivating cells (F3,
   F2) reproduce exactly and sit inside the primary contrasts; only the new controls add information.
7. **Phase 4 wording.** "15 of 16 reproduced" rests on a lenient effect-ratio rule; show rates beside tiers (Filt+Align
   E2E 0.0075 vs 0.042; Mis Mid −8 pp); Unfiltered missed the prospective 1 pp criterion (the superseded fig13 v1
   would have met it: 0.98 / 0.97 pp); Mis E2E Textbook "null" becomes significantly negative position-cancelled;
   bf16 E2E levels need the fp32 bridge. Call the endpoint "forced-choice A/B next-token preference" (Codex AA-01).

## Code / reproducibility fixes (no number changes)
- C1 [verified]: `scripts/e2e_fp32_analysis.py` now fails (two bit-identical Mis E2E F0 fp32 runs at one hash). Pin
  the 8 run ids in a manifest.
- M1 [verified]: `phase4_diagnostics.csv` margin_median empty in all 18 rows (`median` vs `q50` key). One-line fix.
- M2: no hard check ever ran under the fp32-head protocol, nor on an E2E checkpoint (S-14); batched check passes at
  exactly its tolerance (M3). ~5 min GPU (~$0.40) closes both, or state it.
- Tests weaker than claimed (M4); derived tables carry no analysis-script hash (AA-10); p-floors reported as values
  ("4e-5" -> "<= 1e-5" before Holm); NOTES still calls the sign-flip "exact"; GPU/CUDA not in run metadata.

## Report staleness (claims auditor)
Summary dated 18 Nov omits Q1/Q2/corpus; "a scan would test it" after the scan; compute "three pods, ~$28" (seven
pods, ~$47); "two independent reviewers" were Claude subagents; 9 small rounding/stale numbers (list in
claims_review.md); CLAUDE.md does not document C, Q1, Q2, F4-F11 or the corpus scans.

## Cheap discriminating runs suggested (owner's call; budget-constrained)
- Mis E2E under F5-F8, both splits (~$7): tests the two-direction genre story directly.
- Filtered under F0/F1/F4 + "You are a human." on Unfiltered and Filtered (~$8): identity vs content, thesis link.
- One fp32-head batched hard check incl. an E2E model (~$0.40).
