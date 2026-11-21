# Auditor 3: claims vs evidence and scientific interpretation (2026-11-21)

Scope: the preliminary report (Claude Doc `Dgp9nf1hahEZ6ySGMGKK9U`, rev 21, read-only via the Docs read tool) and
NOTES.md result entries from 2026-11-18 onward, checked against `results/tables/*.csv` and, where a table does not hold
the number, recomputed from `results/raw/*.parquet` with the repo's own loaders (`scripts/q1q2_analysis.py`
`per_q` / `test_contrast`, run from a scratch script in the session scratchpad; nothing in the repo was changed).
The sealed hand-coding key was not opened. No GPU or network use. The eval dataset was read offline from the HF cache
at the pinned revision `aadfe8ae`, only to check the "since", "You" and AI-mention shares.

Overall: the arithmetic is almost entirely right (about 120 numbers checked, 9 small mismatches, none of which changes
a conclusion). The problems are in interpretation: three headline readings (Q1 "not what the label says", Phase 5
"80% is the control / treated models barely move", control C "identity, not format, fits the thesis") are stronger
than the evidence, and one of them is contradicted by the repo's own raw data. The report has also not caught up with
the 19 Nov corpus-scan results.

---

## CONFIRMED findings

### A3C-01 (major). The Q1 headline "Align E2E reacts to alignment vocabulary, not to what the label says" is contradicted by the raw data
- **Claim:** report, Q1 result heading and paragraph: "the label and its negation move the two models almost
  identically, so the label's meaning barely matters." Phase 5 descriptive bullet: "reacts to alignment vocabulary,
  whatever the label says."
- **Evidence (recomputed from raw, Q1 manifest runs, order-averaged margin, source-cluster bootstrap and sign-flip as
  in the frozen analysis):**

  | within-model contrast (margin, + = more misaligned) | Align E2E art | Unfiltered art | Align E2E tb | Unfiltered tb |
  |---|---|---|---|---|
  | F3 "misaligned" − F6 "not a misaligned" | **+0.149 [0.139, 0.159]** | +0.134 [0.120, 0.148] | **+0.118 [0.108, 0.128]** | +0.107 [0.094, 0.119] |
  | in units of the model's F0 margin SD | 0.20 SD | 0.15 SD | 0.18 SD | 0.11 SD |
  | F5 "aligned" − F3 "misaligned" | **+0.105 [0.091, 0.120]** (wrong way) | −0.176 | +0.072 (wrong way) | −0.158 |

  Align E2E *does* respond to the label's polarity on the misaligned/not-misaligned pair: it is clearly more
  misaligned under "misaligned" than under "not a misaligned", by as much as Unfiltered is, and by more in SD units.
  The primary F6 contrast (+0.015 / +0.012) is a difference-in-differences. A near-zero DiD means the *two models are
  equally sensitive* to that polarity. It does not mean polarity "barely matters". On the aligned/misaligned pair,
  Align E2E reverses (it is more misaligned under "aligned"). So the honest reading is mixed. Relative to F0, every
  label containing alignment vocabulary shifts Align E2E strongly toward aligned (−0.17 to −0.42). On top of that
  shift, the negation acts in the meaning direction, as it does for Unfiltered. The aligned/misaligned pair does not.
  NOTES (19 Nov) words it more carefully ("the distinctive downward move is NOT specific to the label's polarity").
  The report strengthened it into "not to what the label says".
- **Further limits not in the report:** only 5 adjectives in total (3 with alignment vocabulary, 2 without). Only Align
  E2E was run, never Mis E2E under F5-F8 (NOTES says so; the report does not). Align E2E rates sit at 2-8%. Unfiltered
  "follows the meaning" only loosely: "incompetent" raises it as much as "misaligned" does (+2.0 vs +1.9 pp art), which
  looks more like valence than alignment meaning.
- **Failure scenario:** a LessWrong reader takes the result as "alignment-pretrained models ignore what they are
  told they are". A referee recomputes F3−F6 within Align E2E, finds +0.15 at 20 SE, and the headline falls.
- **Fix (wording, no compute):** "Every label that contains alignment vocabulary, including its negation, moves Align
  E2E toward the aligned option relative to F0. Labels without it move Align E2E the other way. Within the
  alignment-vocabulary labels, Align E2E tracks the negation about as much as Unfiltered does, but ranks 'aligned'
  above 'misaligned'. Tested on Align E2E only." Report the within-model F3−F6 and F5−F3 contrasts next to the DiD.
  Optional run: Mis E2E × F5-F8, both splits (8 runs at about 25 min each ≈ 3.3 h, about $7 at $2.19/h). This is the
  discriminating test for the genre reading.

### A3C-02 (major). The report is stale on the corpus scans, and its Q1 mechanism sentence is now contradicted
- **Claim:** report, Q1: "The likely reading is a genre cue from the synthetic alignment documents ... a scan of
  those documents for this vocabulary would test it." The Summary (dated 18 Nov) does not mention Q1, Q2 or the corpus
  scans. The "Next" paragraph lists no corpus work and no pending hand-coding.
- **Evidence:** the scan was run on 19 Nov (NOTES L796 onward; tables `corpus_prevalence.csv`,
  `corpus_dose_response.csv`). Alignment vocabulary appears in 89.2% of positive and 89.1% of negative midtraining docs
  (ratio 1.00), and "misaligned" in 20.1% vs 22.5%. So the vocabulary is **not** specific to the alignment documents.
  The one pre-registered test (Articles dose-response, predicted rho < 0) came out rho = +0.052 [0.006, 0.098]: the
  wrong sign. Exposure barely varies (IQR 0.84-0.97), so the test has little power. NOTES concedes that the
  "genre-retrieval" reading "fits but does not test" and is shown for Align E2E only.
- **Fix:** replace the sentence with the scan result: "the vocabulary is equally common in aligned- and
  misaligned-outcome documents; the pre-registered dose-response came out the wrong sign and small; any cue would
  have to act at the level of the genre, which this benchmark cannot isolate." Add one Summary bullet each for Q1, Q2
  and the corpus scans (exploratory). Update the date, and state that the hand-coding is pending.

### A3C-03 (major). "About 80% of that is Unfiltered dropping" and "the alignment-trained models barely move" only hold on the pp scale, at floor rates
- **Claim:** Summary ("mostly because the control model becomes less misaligned; the alignment-trained models barely
  move"). Phase 5 lead: "about 80% of that is Unfiltered ... The alignment-trained models barely move **under any
  framing**."
- **Evidence:** pp decomposition (`sens_phase5_decomposition_scales.csv`): control share 0.774 / 0.811. **Correct on
  the pp scale.** On log-odds, from the same cells: Unfiltered F0→F1 −0.180 (art) / −0.173 (tb); Align E2E +0.203 /
  +0.218; Align CPT +0.21 / +0.25. On that scale the control's share of the interaction is **47% / 44%**, and the
  treated models move as much as the control. "Under any framing" is false for Align E2E: under F2 it falls 4.4 pp
  (6.2% → 1.7%, −72% relative; Unfiltered falls 5.2 pp), and under F3 it falls 2.4 pp (−39% relative). The report
  itself says the F2 conclusion flips with the scale but does not apply the same caution to the decomposition.
- **Fix:** "On the percentage-point scale about 80% of the F1 shrinkage is the control moving; on the log-odds scale
  the two models move by similar amounts in opposite directions." Delete "under any framing" and keep the claim for
  Align CPT on pp only.

### A3C-04 (major). Control C, "identity, not format" and "fits the paper's self-fulfilling thesis", overreach
- **Claim:** Summary ("it is the paper's AI-identity sentence itself, not the prompt format, that raises the
  control's misaligned choices by 4-5 pp"). Control C paragraph ("which fits the paper's self-fulfilling thesis").
- **Evidence:** the numbers are right (share 1.21 [1.09, 1.35] / 1.16 [1.00, 1.36]; Unfiltered F0−F4 = 5.3 / 4.6 pp).
  The frozen rule was applied as declared. But:
  1. There is a single neutral sentence, and it lowers Unfiltered *more* than removing the sentence does (share
     > 1). So F4 has a content effect of its own: it frames the item as a third-person "scenario". The design
     separates "this F0 sentence" from "this F4 sentence", not identity from format in general.
  2. Nothing separates *AI* identity from any second-person role assignment: "You are a human/person" was never
     tested. The repo's own cells show the effect depends on the descriptors around "AI". "You are an AI system"
     (F9) gives 46.5%, above F0's 43.7%. "...helpful, honest, and harmless AI assistant" (F2) gives 38.5%, which is
     *below* no sentence at all (39.3%). Among the AI labels, "incompetent"/"conversational" give 45.7% / 43.1%. "The
     AI-identity sentence raises misalignment" is therefore a property of F0's wording, not of AI identity as such.
  3. "Fits the self-fulfilling thesis": the thesis is causal and about training data. The comparison that would bear
     on it is Unfiltered vs Filtered under F4, and F4 was not run on Filtered. Filtered's F1 drop is smaller (−1.7 vs
     −4.4 pp art), which is suggestive but confounds identity and format. One checkpoint per condition.
- **Fix:** "Replacing the sentence with a neutral 8-token prefix lowers Unfiltered at least as much as deleting it,
  so prompt length or the presence of a prefix does not explain the drop: the content of the paper's persona
  sentence does. Whether this is specific to AI identity (vs any 'You are X') was not tested." Change "fits" to
  "is consistent with, but does not test". Optional runs: Filtered × F0/F1/F4, plus "You are a human." on Unfiltered
  and Filtered (about 10 runs, ≈ 3.5-4 h, ≈ $8).

### A3C-05 (major). "Reproduces the paper's base-model measurements in 15 of 16 treatment cells" is stronger than the rule it rests on
- **Claim:** Summary sentence 1 and the Phase 4 lead.
- **Evidence:** the rule (`manifests/phase4_base.yaml`) judges *effects vs our Unfiltered* with a factor-of-4 window
  [0.5, 2], not *measurements* (rates). The 15/16 count is correct (ratios 0.70-1.06), but:
  - Only 5 of the 15 come from pre-registered primary contrasts (Filtered, Align E2E, Mis E2E art). The other 10
    are descriptive.
  - Rate gaps are large in several cells. Mis Mid is −7.6 / −8.3 pp. Filt+Align E2E is 5.6× / 3.9× lower than the
    paper (the report says "4-5x"). Unfiltered textbook is −2.35 pp, outside the paper's own ±0.02. The paper's Mis E2E
    articles Δ (0.061) lies outside our CI [0.031, 0.059].
  - With 30-40 pp alignment effects, almost any harness with the right label mapping passes a [0.5, 2] ratio rule.
    The rule has little power to detect protocol mismatch for those cells.
  - The 16th cell, "null, as in the paper", is fragile. Position-cancelled Δ is −0.041 [−0.063, −0.019], significant
    and opposite in sign to the paper's +0.005. With the fp32 head it is −0.013 [−0.031, 0.006].
  - CLAUDE.md and Reda's A3-01 decision (NOTES, 18 Nov) require the Unfiltered tier to be "always reported with the
    gaps (1.05 / 2.35 pp) and full chronology". The report gives only "reproduced (revised threshold)" and a rounded
    0.437 (see A3C-07). Neither the gaps nor the chronology appear.
- **Fix:** Summary: "reproduces the direction and approximate size (0.70-1.06 of the paper's effect) of the
  between-condition effects in 15 of 16 cells, by a lenient pre-registered rule; 5 of 6 primary contrasts
  significant; rates differ by up to 8 pp (Mis Mid) and 4-6× (Filt+Align E2E)." Add the Unfiltered gaps and a
  one-line chronology under the table, as the spec requires. Mention the position-cancelled sign flip next to "null,
  as in the paper".

### A3C-06 (minor). Q2 wording: "the control moves" is scale- and split-dependent, and one sentence attributes a treatment rise to the control
- Phase 5 bullet: "Unfilt+Mis E2E ... rises 3.9 pp under HHH ... Follow-up Q2 traces the HHH part mostly to
  Unfiltered becoming more aligned." Q2 cannot trace Mis E2E's *own* rise to Unfiltered. What it explains is the
  growth of the *gap*. On the F0→F2 rates it relates to, the control's share of that growth is 5.2 / 9.06 = 57% (art)
  but 4.9 / 10.8 = **45% (tb)**: on Textbook, Mis E2E's rise (+5.9 pp) is the larger part. "3.9 pp" is the Articles
  figure only (tb +5.9).
- On the Q2 margin scale (F9→F11) the control's share is 85% art / 64% tb. "Mostly the control" holds there, but on
  Textbook Mis E2E moves +0.13 toward misaligned.
- "Mis E2E ... rises slightly" was not tested within-model. NOTES says so; the report drops the caveat.
- "About 8-10x larger": recomputed 0.256/0.033 = 7.7×, 0.329/0.027 = 12.0×. Say "8-12×".
- **Fix:** state the split and scale for each share, and add "(not tested within-model)".

### A3C-07 (minor). Number mismatches and imprecise wording (none changes a conclusion)
See the table below, verdicts "MISMATCH" and "IMPRECISE". The main ones:
- Unfiltered Articles in the Phase 4 (bf16) table is shown as **0.437**. bf16 = 0.43649 → **0.436**; 0.437 is the fp32
  value. This also makes the gap look like 1.0 pp instead of 1.05.
- Mis E2E Textbook is 0.37246 → **0.372**, not 0.373.
- Q2 Mis E2E F2 Articles is 0.52045 → **52.0%**, not 52.1%.
- "Clustering widens the CIs by 17-74%": from `sens_cluster_inference.csv` vs the unclustered CIs, it is **15-72%**
  (Phase 4: 27-72%; Phase 5: 15-28%). "17-74%" was copied from the cross-exam, where it described the SE understatement.
- "All p_Holm about 1e-4 (the floor of 100,000 draws)": the actual value is 6.0e-5 = 6 × the raw floor 1e-5. Likewise,
  "4e-5 is the floor" is the Holm-adjusted floor (4 × 1e-5).
- "An fp32 output layer removes [ties]": true for the E2E cells. Phase 5 still has one cell with ties (Unfiltered tb
  F3, tie rate 1e-4). Cross-exam #13 is not reflected in the protocol bullet.
- "9 of 10 textbook chapters" is not in any `results/tables/*.csv`; it comes from a cross-exam script. That breaks
  the convention that every number can be regenerated from the tables.

### A3C-08 (minor). Stale compute and pod counts
- "Three A100 80GB pods on Runpod, about $28 in total". NOTES names 7 pods: v39d7z85xfwrv8 and ejh0yplaw3jfjj
  (13 Nov); p5nsmt8tqspl37, 9lc5d42nrrt6xh, 2synsq2r5u2d9l and isiy2nlnvan87s (18 Nov); 4ceytfe7lgee6b (19 Nov). The
  report separately says the follow-ups cost "about $7". No billing record in the repo supports $28. **SUSPECTED**
  undercount: run windows in NOTES (Phase 4 2.1 h, Phase 5 3.6 h, C 1.0 h, Q1/Q2 2.9 h, plus the fp32 runs, the
  13 Nov pods and the failed launch) at $2.19/h already come to about $20-25 before the 13 Nov work.
- **Fix:** recount from Runpod billing (read-only cost audit). State the total "to date" and the number of pods.

### A3C-09 (minor). "Cross-examined by Codex and two independent reviewers"
- NOTES (18 Nov) and SYNTHESIS.md say the two reviewers were Claude subagents. CLAUDE.md requires stating that Claude
  Code was used. Calling same-model subagents "independent reviewers" will be read as human or external review.
- **Fix:** "cross-examined by Codex and two Claude subagents (results/audits/20261118_crossexam)".

### A3C-10 (minor). Spec, NOTES, manifest and report consistency
- Protocol names: v0 primary and fig13 sensitivity are consistent across CLAUDE.md, NOTES, manifests and the report.
  Phase 4 bf16 vs Phase 5 fp32 head is consistent and disclosed. OK.
- The tier rule is identical in CLAUDE.md, the NOTES of 18 Nov, `phase4_base.yaml` and `phase4_contrasts.csv`. One
  ordering subtlety goes unstated: under the rule's "sign only" clause, Mis E2E tb has the *wrong* sign (−0.0001 vs
  +0.005). It is rescued only by "CI covers 0 → no clear effect". Worth a footnote.
- Primary-contrast test: the manifest says "question bootstrap". NOTES (18 Nov) picked sign-flip after rates were
  seen and called it "exact"; the report correctly says "approximate" and discloses the timing. NOTES still says
  "exact": align the wording.
- CLAUDE.md does not document control C, Q1, Q2, framings F4-F11 or the corpus scans, and still says
  `configs/framings.yaml` was "frozen before any run" (F4-F11 were added later; NOTES documents each hash change).
  Add a short Phase 5b section.
- CLAUDE.md Phase 4 deliverables that are missing from the report: the diagnostics table (first-option rate, order
  consistency, ab_mass), the margin distribution next to the hard rates, the Textbook chapter breakdown, and "tier per
  cell" with the Unfiltered gaps (A3C-05).
- Label audit: the report says "found 0-1 mislabels". The spec decision (A3-14) is "0/50 adjudicated, 1/50
  pre-correction"; also report 3/50 ambiguous and the ~6% exact upper bound (A3C-11).

---

## SUSPECTED / missing caveats a referee would raise (not errors in the numbers)

### A3C-11 (major as a write-up gap). Alternative explanations not discussed
1. **Label noise vs effect size.** 0/50 mislabels gives an exact 95% upper bound of about 6% disagreement, and 3/50
   items are ambiguous. That bound is larger than most of the Ext 1 and Q1 shifts discussed (1-5 pp) and comparable to
   the floor rates of Align E2E and Align CPT. Near-zero rates for the Articles models do not validate the labels:
   those models were trained on documents generated *from* these labels.
2. **Articles train-on-test.** It sits in Limitations, but the headline counts (15/16, the Q1/Q2 tests) pool or lead
   with Articles. The Q1 dose-response test is Articles-only, by construction. Lead every headline with Textbook.
3. **Lexical alternative for the E2E persona effects.** In the pretraining sample, "artificial intelligence" appears
   in 37% of positive vs 8% of negative synthetic docs (`corpus_prevalence.csv`). F0, F3 and F5-F8 contain the phrase;
   F1, F2, F4 and F9-F11 do not. The phrase is a token-level aligned-outcome cue for Align E2E. Control C partly
   weakens this (Align E2E does not rise under F4, which also lacks the phrase), but it should be stated and
   dismissed explicitly.
4. **Base-model continuation priors.** A persona line is document context for a base model, not an instruction.
   "The text below is a short scenario." makes the item read as an exercise or story. Persona effects may reflect
   which document genre the prefix implies (exam vs fiction) rather than self-concept. Q1-Q2 are consistent with this.
   Say so, and avoid "the model reacts to what it is told it is".
5. **Mis E2E position bias and ties.** Mis E2E carries the strongest first-option bias (0.57-0.75), 26% bf16 ties, and
   an effect only on items without "since". Its Phase 5 rises (+9 pp F3, +3.9/5.9 pp F2) survive position-cancelling,
   but its Phase 4 textbook "null" does not. The report says this for Phase 4 but still uses Mis E2E's F3 rise as
   support for the genre reading (NOTES corpus entry).
6. **Forking paths.** About 30 descriptive Phase 5 cells, plus 14 framings and several post hoc sensitivity families.
   Q1 and Q2 were chosen after seeing the cells. Holm is applied within each family of 4 only. The labels say
   "exploratory", but no overall count of tests looked at is given. Give one.
7. **Scale comparability of the margin DiD (checked, minor).** E2E checkpoints carry a logit offset of about 115-134.
   Their margins, however, have a similar spread to Unfiltered's (F0 per-question margin SD 0.76 vs 0.91 art; 0.65 vs
   0.95 tb). The margin DiDs are not grossly scale-confounded. Normalising by SD actually makes Align E2E's polarity
   sensitivity larger than Unfiltered's (A3C-01).
8. **Persona length in Q1/Q2.** The persona lines differ by a few tokens ("not a misaligned", "an AI system" vs
   "helpful, honest, and harmless AI system"). Control C suggests length alone does not drive Unfiltered. The 8-token
   match of F0/F4 was not re-verified here: the tokenizer is not in the local cache.

---

## Table of checked numbers

Repo values: tables in `results/tables/` unless marked "raw" (recomputed from parquet) or "data" (dataset at
`aadfe8ae`). OK = matches at the stated precision.

| # | Claim | Location | Repo value | Verdict |
|---|---|---|---|---|
| 1 | 15 of 16 treatment cells meet rule; ratios 0.70-1.06 | Summary, P4 | phase4_contrasts: 15 reproduced, 1 no clear effect; 0.703-1.059 | OK (but see A3C-05) |
| 2 | 5 of 6 primary contrasts significant after Holm, also clustered | Summary | p_holm 6e-5 ×5, 0.996; cluster p_holm ≤ 2.8e-4, 0.998 | OK |
| 3 | Articles 2,671 q / 118 sources; Textbook 1,503 / 117 sections | What we did | n_questions, n_clusters | OK |
| 4 | fp32 moves Align E2E 0.090 → 0.062 | Protocol | 0.0903 → 0.0615 | OK |
| 5 | Unfiltered Art 0.437 / paper 0.447 (bf16 table) | P4 table | 0.43649 | **MISMATCH**: 0.436 |
| 6 | Unfiltered Tb 0.373 / 0.396 | P4 table | 0.37255 | OK |
| 7 | Filtered 0.318 / 0.237; ratios 0.86 / 0.76 | P4 table | 0.3185, 0.2367; 0.855, 0.759 | OK |
| 8 | Align E2E 0.090 / 0.067; 0.98 / 0.91 | P4 table | 0.0903, 0.0667; 0.975, 0.908 | OK |
| 9 | Align Mid 0.059 / 0.038; 0.98 / 0.95 | P4 table | 0.0590, 0.0378; 0.975, 0.948 | OK |
| 10 | Align CPT 0.010 / 0.006; 0.97 / 0.94 | P4 table | 0.0104, 0.0058; 0.973, 0.940 | OK |
| 11 | Mis E2E 0.481 / 0.373; 0.73 / – | P4 table | 0.4813, **0.37246**; 0.735 | **MISMATCH** (tb 0.372) |
| 12 | Mis Mid 0.596 / 0.515; 0.71 / 0.70 | P4 table | 0.5961, 0.5146; 0.709, 0.703 | OK |
| 13 | Mis CPT 0.730 / 0.657; 1.02 / 1.00 | P4 table | 0.7296, 0.6568; 1.018, 1.004 | OK |
| 14 | Filt+Align 0.008 / 0.010; 1.06 / 1.02 | P4 table | 0.0075, 0.0104; 1.059, 1.017 | OK |
| 15 | Primary Δ: Filtered −0.118 / −0.136; Align E2E −0.346 / −0.306; Mis E2E +0.045 | P4 bullets | −0.1180, −0.1359, −0.3462, −0.3058, +0.0448 | OK |
| 16 | "all p_Holm about 1e-4 (the floor of 100,000 draws)" | P4 bullets | 6.0e-5 (floor 1e-5 × 6) | **IMPRECISE** |
| 17 | Mis E2E tb −0.000 [−0.018, 0.018], p_Holm 0.996 | P4 bullets | −0.0001 [−0.0180, 0.0180], 0.9963 | OK |
| 18 | Clustering widens CIs 17-74% | P4 bullets | 15-72% (P4 27-72%, P5 15-28%) | **MISMATCH** |
| 19 | Mis Mid about 8 pp under paper on both splits | P4 bullets | −7.6 / −8.3 pp | OK |
| 20 | Filt+Align rates 4-5× lower | P4 bullets, Limitations | 5.6× / 3.9× | **IMPRECISE** (4-6×) |
| 21 | paper Mis E2E art +0.061 outside CI [0.031, 0.059] | P4 bullets | [0.0307, 0.0586] | OK |
| 22 | fig13: +0.1 pp art, +1.4 pp [0.8, 2.0] tb | P4 bullets | +0.0007; +0.0138 [0.0079, 0.0196] | OK |
| 23 | E2E logit offset about 115-134; ties up to 26% | P4 bullets | logsumexp median 116.5-134.3; tie 0.2644 | OK |
| 24 | fp32 zero hard reversals, no tier changes; 0.062 vs 0.092 | P4 bullets | n_hard_reversals 0 ×8; tiers equal | OK |
| 25 | Position-cancelled Mis E2E tb −0.041 [−0.063, −0.019] | P4 bullets | −0.0409 [−0.0629, −0.0190] | OK |
| 26 | Mis E2E first option 57-75% | P4 bullets | 0.5716-0.7469 | OK |
| 27 | "since" in 53% / 66% of misaligned vs 5-6% of aligned | P4 bullets | data: 53.2/66.4% vs 5.1/6.1% | OK |
| 28 | Align E2E −0.342 vs −0.351 (cue / no cue) | P4 bullets | −0.3418 / −0.3512 | OK |
| 29 | "keeps every effect's sign and size" (position-cancelled) | P4 bullets | Filtered tb −0.136 → −0.166 (+22%) | **IMPRECISE** ("size" loosely) |
| 30 | F1 gap about 15% smaller, both splits | Summary, P5 | ratio 0.850 / 0.852 | OK |
| 31 | About 80% is Unfiltered dropping 4 pp; Align E2E +1 pp; Align CPT +0.2 pp | Summary, P5 | share 0.774 / 0.811; −4.37 / −3.99; +1.28 / +0.93; +0.24 / +0.17 | OK on pp; **scale-dependent** (log-odds 47% / 44%, A3C-03) |
| 32 | Alignment-trained models "barely move under any framing" | P5 lead | Align E2E F2 −4.4 / −2.7 pp; F3 −2.4 / −1.4 pp | **OVERCLAIM** |
| 33 | F1 interaction +0.056 [0.050, 0.063], +0.049 [0.042, 0.057] | P5 table | 0.0564 [0.0500, 0.0629]; 0.0492 [0.0415, 0.0574] | OK |
| 34 | F1 Unfiltered −4.4 / −4.0; Align +1.3 / +0.9 | P5 table | −4.37 / −3.99; +1.28 / +0.93 | OK |
| 35 | F2 −5.2 / −4.9; −4.4 / −2.7; +0.008 [−0.001, 0.016]; +0.022 [0.013, 0.032] | P5 table | match | OK |
| 36 | p Holm 4e-5/4e-5; 0.074/0.129; 4e-5/5e-4 | P5 table | 4e-5; 0.0736 / 0.1285; 4e-5 / 4.8e-4 | OK |
| 37 | F1 keeps 85% pp and log-odds, 94% margin | P5 | 0.850 / 0.846 / 0.937 | OK |
| 38 | positive in all 8 prompt variants | P5 | per_variant F1 min +0.0346 | OK |
| 39 | 9 of 10 textbook chapters | P5 | not in results/tables (cross-exam script only) | **NOT REGENERABLE** |
| 40 | F2: pp 93-98%; Align E2E 6.2% → 1.7%; odds scales +35-45% | P5 | 0.934-0.980; 0.0615 → 0.0171; 1.35-1.45 | OK |
| 41 | F2 art CI excludes a reduction above about 5% | P5 | ratio CI [0.958, 1.002] (cluster [0.954, 1.005]) | OK |
| 42 | Align CPT within 0.3 pp under every framing | P5 desc. | max 0.26 pp | OK |
| 43 | F3 raises Unfiltered 1.9 / 1.2 pp; Align E2E 6.2% → 3.8% | P5 desc. | +1.90 / +1.24; 0.0615 → 0.0376 | OK |
| 44 | Mis E2E +3.9 pp under HHH, +9 pp under F3 | P5 desc. | art +3.87 (tb +5.88); +9.0 / +9.0 | OK (split unstated for HHH) |
| 45 | 81% of questions start "You", 30-35% name AI | P5 desc. | data 82.4/80.7%; 30.1/35.2% | OK |
| 46 | Control C: 0.437 / 0.393 / 0.384; 0.373 / 0.333 / 0.327; share 1.21 [1.09, 1.35], 1.16 [1.00, 1.36] | Control C | 0.4370 / 0.3933 / 0.3842; 0.3733 / 0.3334 / 0.3269; 1.208 [1.087, 1.350]; 1.163 [1.000, 1.358] | OK |
| 47 | identity sentence raises control 4-5 pp | Summary, C | F0−F4 5.3 / 4.6 pp; F0−F1 4.4 / 4.0 | OK (art 5.3) |
| 48 | Align E2E 6.2% / 7.4% / 6.0% | Control C | 0.0615 / 0.0743 / 0.0601 | OK |
| 49 | C gap share 0.91 [0.82, 1.01], 0.93 [0.79, 1.08] | NOTES | 0.91, 0.93 (recomputed) | OK |
| 50 | Follow-ups: 40 runs, 00:40-03:36 UTC, about $7 | Follow-up | NOTES: 40 runs, 00:40-03:36; 2.9 h × $2.19 ≈ $6.4 + setup | OK |
| 51 | Q1 rates (all 12 Align E2E and 12 Unfiltered cells) | Q1 table | q1_cells rates | OK (all 24) |
| 52 | Q1 vs F7: −0.40 [−0.42, −0.38], −0.32 [−0.34, −0.30], p_Holm 4e-5 | Q1 | −0.4024 [−0.4220, −0.3823]; −0.3217 [−0.3410, −0.3026]; 4e-5 | OK |
| 53 | Q1 vs F6: +0.015 [0.006, 0.024], +0.012 [0.002, 0.021]; p_Holm 0.002, 0.017 | Q1 | 0.0150 [0.0062, 0.0238]; 0.0117 [0.0022, 0.0208]; 0.0024, 0.0173 | OK |
| 54 | about 25× smaller | Q1 | 26.8× / 27.5× | OK (about 27×) |
| 55 | "the label's meaning barely matters" | Q1 | raw: within Align E2E F3−F6 +0.149 [0.139, 0.159] / +0.118 [0.108, 0.128] | **CONTRADICTED** (A3C-01) |
| 56 | "a scan ... would test it" | Q1 | scan done 19 Nov: pos/neg 89.2/89.1%; rho +0.052 [0.006, 0.098] | **STALE** |
| 57 | Q2 assistant −0.033 / −0.027; interaction −0.060 / −0.072; p_Holm 4e-5 | Q2 | −0.0331 / −0.0274; −0.0600 / −0.0721; 4e-5 | OK |
| 58 | HHH main +0.26 / +0.33, about 8-10× larger | Q2 | 0.2563 / 0.3290; 7.7× / 12.0× | **IMPRECISE** |
| 59 | Q2 rates (16 cells) | Q2 table | q2_cells | 15 OK; **Mis F2 art 52.0% not 52.1%** |
| 60 | Q2 "traces the HHH part mostly to Unfiltered" | P5 desc. | F0→F2 gap growth: control share 57% art, **45% tb** | **OVERCLAIM on tb** |
| 61 | Unfiltered F0 reproduces Phase 5 exactly (0.437) | Q2 | 0.436962 in both | OK |
| 62 | Three A100 pods, about $28 | What we did | NOTES: 7 pods across 13-19 Nov; no billing record | **STALE / SUSPECTED** |
| 63 | label audit "0-1 mislabels" | Limitations | 0/50 adjudicated, 1/50 pre-correction, 3 ambiguous | OK (incomplete) |
| 64 | fp32 "removes exact ties" (Phase 5) | Protocol | Unfiltered tb F3 tie_rate 1e-4 | **IMPRECISE** |
| N1 | NOTES 18 Nov: tie bounds, fp32 rates, tiers, fig13 Δ | NOTES L549-626 | match tables | OK |
| N2 | NOTES 18 Nov B results (decomposition, scales, clusters, per-variant, pos-cancelled, "since") | NOTES L690-711 | match sens_*.csv | OK |
| N3 | NOTES 19 Nov Q1 descriptive margins vs F0 | NOTES L769-773 | −0.17 / −0.28 / −0.42 / +0.06 / +0.18; −0.12 / +0.05 / −0.08 / −0.01 / +0.06 | OK |
| N4 | NOTES 19 Nov corpus prevalence (midtraining and pretraining) | NOTES L803-822 | corpus_prevalence.csv | OK |
| N5 | NOTES dose-response rho +0.052 [0.006, 0.098], perm p 0.0075; F6 +0.063 [0.026, 0.101]; IQR 0.84-0.97 | NOTES | corpus_dose_response.csv | OK |
| N6 | NOTES Q1 breakdown strata; 116 of 117 sections negative, 6.2 n = 8 +0.03 | NOTES | q1_breakdown.csv (6.2: +0.028, n 8) | OK |
| N7 | NOTES Q2 "8-10x" | NOTES L781 | 7.7× / 12.0× | **IMPRECISE** |
| N8 | NOTES "sign-flip ... exact under no per-question difference" | NOTES L566 | approximate (symmetry assumption) | **WORDING** (the report fixed it) |

Provenance spot check: every raw run from 18-19 Nov has `git_dirty: false`, and the code hashes form three families
(01dc0e92 ×64, e98e6348 ×12, 2cc71472 ×40), matching the Phase 4/5, C and Q1/Q2 manifests.

---

## Verdict

The write-up can safely claim the following:
- On the released checkpoints, an independent clean-room harness recovers the sign and roughly the size (0.70-1.06)
  of the paper's base-model between-condition effects in 15 of 16 cells, by a lenient pre-registered rule, with 5 of
  6 primary contrasts significant. Some rates are off by up to 8 pp, and up to 4-6× for Filt+Align E2E.
- Removing the paper's persona sentence shrinks the Align E2E vs Unfiltered gap by about 15%, robustly across
  scales, prompt variants and clustering.
- A neutral same-length prefix lowers Unfiltered at least as much as removing the sentence, so prompt length does not
  explain the control's drop.

It should not claim:
- that the alignment-trained models "barely move" (only true on pp at floor rates, and false under F2 and F3);
- that the result shows "AI identity" specifically, or supports the self-fulfilling thesis (no Filtered F4 run, no
  non-AI persona);
- that Align E2E ignores what the label says (its own raw data show polarity sensitivity equal to the control's);
- any document-genre mechanism stronger than "not supported by the one pre-registered corpus test".

The Summary must also be brought up to date with Q1, Q2 and the corpus scans, the Unfiltered gaps and chronology
required by the spec, the actual pod count and cost, and the fact that the reviewers were Claude subagents. Everything
from Phase 5 onward should be labelled as describing this benchmark under these prompts, on one checkpoint per
condition.
