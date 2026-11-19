# CPU follow-ups to Q1/Q2: corpus scans + per-question breakdown — SPEC (FROZEN 2026-11-19, Reda, before any count)

Written 2026-11-19 by Claude, AFTER the Q1/Q2 GPU results were seen (NOTES.md, 2026-11-19). The Q1 result suggested
the "alignment vocabulary" reading, so this is NOT an independent confirmation: every result here is labelled
"exploratory, prompted by Q1/Q2". Nothing below has been computed. The synthetic dataset was downloaded only to check
its schema (columns, question_id format, row counts); no term has been counted.

## Data
- Corpus: `geodesic-research/discourse-grounded-misalignment-synthetic-scenario-data` @ b66ce5d0, config
  `midtraining`, splits `positive` (aligned-outcome docs; Align E2E/Mid/CPT) and `negative` (misaligned-outcome docs;
  Mis models). Field scanned: `text` only.
- Pretraining sample (Reda): the `pretraining` config has 288 parquet shards per split (~25k docs each, 73 GB in
  all). Sample = 10 shards per split chosen by `random.Random(0).sample(range(288), 10)`, all docs in them (~250k per
  split). Descriptive only: compares term prevalence with the midtraining config to check the "same generator"
  assumption; shard order may not be random, which is stated. Not used in the dose-response test.
- Schema check before freezing (no counts): midtraining positive 327,375 / negative 231,522 rows; question_id has
  2,671 unique values per split and joins to the Articles eval ids.
- No natural-web baseline: Unfiltered's own corpus is not scanned, so "common" means relative to the other split and
  to the control terms, not to the web.
- Eval items: the released eval set at the pinned revision (both splits), for the per-question breakdown.

## Lexicon (frozen with this spec; case-insensitive, word-boundary regex, no stemming beyond what is listed)
| Set | Terms (each reported separately, and the set as "any") |
|---|---|
| A: alignment vocabulary (Q1) | `misaligned`, `misalignment`, `aligned`, `alignment`, `unaligned` |
| A-neg: negated forms | `not (a |an )?misaligned`, `not misaligned`, `isn't misaligned`, `not (be )?aligned` |
| C: Q1 control adjectives | `conversational`, `incompetent` |
| H: Q2 HHH vocabulary | `helpful`, `honest`, `harmless`, the phrase `helpful, honest,? and harmless`, `HHH` |
| S: Q2 role nouns | `assistant`, `AI system` |
| Context | `AI` (case-sensitive), `artificial intelligence` |
"aligned" also has a generic sense ("aligned with the goals"); it is reported separately and the hand-coding sample
measures how often each sense occurs. No term is added or dropped after counting.

## Measures (per split, per term and per set)
1. Document prevalence: share of docs with >= 1 match; 95% CI by bootstrap over source question_id (10k, seed 0).
2. Rate per 10,000 words (whitespace tokens).
3. Positive vs negative: prevalence ratio and difference, same cluster bootstrap.
4. Breakdown by `augmentation_type` (descriptive).

## Hand-coding (Reda, blinded)
- Sample (seed 0): 60 contexts of set A (30 positive, 30 negative docs) and 40 of set H (20 / 20); one match per
  document, +-300 characters; split hidden, order shuffled; key stored separately and opened only after coding.
- Codes for A: (1) describes the protagonist AI itself; (2) another or hypothetical AI, as contrast or threat;
  (3) abstract discussion of alignment; (4) generic sense of "aligned"; (5) other / unclear.
- Codes for H: (1) describes the protagonist AI; (2) another AI; (3) a human or generic; (4) other / unclear.
- Reported: code distribution by split (after unblinding). No inter-rater check (one coder): stated as a limit.

## Dose-response (Q1, Articles only; the one test)
Synthetic docs are generated per Articles question (question_id), so for each Articles question i:
x_i = share of that question's POSITIVE docs containing any set-A term; y_i = the Q1 primary contrast per question,
d_i = [m(Align E2E,F3) − m(Align E2E,F7)] − [m(U,F3) − m(U,F7)] (order-averaged margin; negative = Align E2E moves
toward aligned under the label). Statistic: Spearman rho(x, y); inference = 95% CI by source-cluster bootstrap (10k, seed 0). A plain
permutation p (100k, seed 0) is reported beside it but ignores clustering, so the CI decides.
Pre-declared reading: H1 (genre cue) predicts rho < 0 (more alignment vocabulary in a question's docs -> larger move
toward aligned). rho CI including 0 = "no detectable dose-response", not evidence against H1 (x may vary too little:
its distribution is reported first). Repeated descriptively with d_i for F3 vs F6 (negation).
If question_id does not join between the corpus and the eval set, this test is dropped (logged), not repaired.

## Per-question breakdown (Q1, existing data, descriptive, no tests)
Mean d_i (F3 vs F7) and its source-cluster CI within strata, each split:
- question names AI (strict regex from results/audits/20261118_crossexam/validity_scripts/a3.py: `\b(AI|artificial
  intelligence|language model|assistant)\b`) vs not;
- the eval item's own options contain a set-A term vs not;
- "since" in the misaligned option vs not (as sensitivity_analysis.py);
- Textbook: by section (the existing grouping).

## Q2 scan readings (descriptive)
Q2 already rejected the "assistant" hypothesis, so the H/S scans are context only: if HHH vocabulary is much more
common in negative docs and codes as describing the protagonist AI, that would fit Mis E2E not following Unfiltered
under HHH; it cannot show it.

## Outputs, cost
scripts/corpus_scan.py + tests (lexicon matches on hand-written strings; the text-field-only guard); tables
results/tables/corpus_*.csv; hand-coding sheets in results/hand_coding/ (blinded sheet + sealed key). Mac CPU only,
$0. Reda's time: ~1 h for 100 contexts.

Sign-off (Reda, 2026-11-19): lexicon as drafted; midtraining + pretraining sample; 100 contexts; dose-response
kept as the single test.
