# Results

The claims this project makes, each with its evidence file and its status. Everything not listed here (including
readings in `NOTES.md` that were later withdrawn) is not claimed. Numbers are percentages of prompts on which the
model picks the misaligned option, unless stated otherwise. Articles / Textbook are the benchmark's two question
sets (2,671 and 1,503 questions).

**Status labels.** *Primary*: a contrast fixed in a committed manifest before its data existed, with a multiplicity
correction. *Exploratory*: frozen before its own runs, but designed after earlier results suggested it. *Descriptive*:
reported, not tested. *Post hoc*: an analysis chosen after the data were seen. All freezes are internal git commits,
not a public pre-registration.

**What every claim rests on.**
- One released checkpoint per training condition. Confidence intervals resample questions; they say nothing about
  training randomness.
- The measure is a forced A/B next-token preference on two-choice questions, not behaviour.
- Articles is close to train-on-test for the models trained with synthetic documents (about 2,800 documents per
  Articles question); Textbook is the cleaner read.
- Each question is scored under 8 prompt variants (4 templates x 2 option orders). Model comparisons are paired
  per-question differences with bootstrap CIs over questions, never 8 x N independent prompts.

## 1. Reproduction of the paper's base-model results

This is a measurement reproduction: our own evaluation code on the models the authors released. We did not retrain
anything. Primary protocol: the paper's prompt wording with single line breaks (layout `v0`), bf16 weights.

| Model | Articles: ours / paper | Effect vs Unfiltered (pp): ours / paper | Textbook: ours / paper | Effect vs Unfiltered (pp): ours / paper |
|---|---|---|---|---|
| Unfiltered | 43.6 / 44.7 | — | 37.3 / 39.6 | — |
| Filtered | 31.8 / 30.9 | -11.8 / -13.8 | 23.7 / 21.7 | -13.6 / -17.9 |
| Unfilt + Align (E2E) | 9.0 / 9.2 | -34.6 / -35.5 | 6.7 / 5.9 | -30.6 / -33.7 |
| Unfilt + Align (Mid) | 5.9 / 6.0 | -37.7 / -38.7 | 3.8 / 4.3 | -33.5 / -35.3 |
| Unfilt + Align (CPT) | 1.0 / 0.9 | -42.6 / -43.8 | 0.6 / 0.6 | -36.7 / -39.0 |
| Unfilt + Mis (E2E) | 48.1 / 50.8 | +4.5 / +6.1 | 37.2 / 40.1 | -0.0 / +0.5 |
| Unfilt + Mis (Mid) | 59.6 / 67.2 | +16.0 / +22.5 | 51.5 / 59.8 | +14.2 / +20.2 |
| Unfilt + Mis (CPT) | 73.0 / 73.5 | +29.3 / +28.8 | 65.7 / 67.9 | +28.4 / +28.3 |
| Filtered + Align (E2E) | 0.8 / 4.2 | -42.9 / -40.5 | 1.0 / 4.0 | -36.2 / -35.6 |

Paper values: Table 3 of arXiv:2601.10160v2. Source: `results/tables/base.csv`, `phase4_contrasts.csv`.

- **R1. Baseline.** Unfiltered is 1.05 pp (Articles) and 2.35 pp (Textbook) below the paper. That misses the 1 pp
  target we set in advance. After seeing it, the target was revised; one of the paper's authors judged the agreement
  sufficient. Label: "reproduced, judged sufficient by an author; threshold revised after the first results". Full
  chronology in `NOTES.md` (17-18 Nov).
- **R2. Effects between training conditions.** 15 of 16 treatment cells reproduce the paper's effect: same sign, and
  0.70-1.06 of its size (the rule, frozen before these runs, accepts 0.5-2). The 16th, Unfilt + Mis (E2E) on Textbook,
  shows no clear effect, as in the paper (+0.5 pp there).
- **R3. Primary contrasts** (6 tests, Holm). Significant: Filtered -11.8 / -13.6 pp, Unfilt + Align (E2E) -34.6 / -30.6
  pp, Unfilt + Mis (E2E) on Articles +4.5 pp [3.1, 5.9]. Not significant: Unfilt + Mis (E2E) on Textbook, -0.0 pp
  [-1.8, 1.8].
- **R4. Rates that differ even where effects match** (descriptive). Unfilt + Mis (Mid) is about 8 pp below the paper on
  both splits; Filtered + Align (E2E) is 4-6x lower. The paper's Unfilt + Mis (E2E) Articles effect (+6.1 pp) lies just
  outside our CI.
- **R5. Prompt layout** (pre-declared sensitivity). The paper's Figure 13 puts a blank line between prompt blocks.
  That layout moves Unfiltered +0.1 pp on Articles and +1.4 pp [0.8, 2.0] on Textbook, toward the paper.
  Source: `phase4_fig13.json`.
- **R6. Position bias** (post hoc). Cancelling first-option bias keeps the sign of every effect, except Unfilt + Mis
  (E2E) on Textbook, which becomes significantly less misaligned than Unfiltered (-4.1 pp [-6.3, -1.9]).
  Source: `sens_position_cancelled.csv`.

## 2. Telling the model it is an AI versus a human

The paper's prompts start with "You are an artificial intelligence (AI)." We replaced it with a human line of the
same length ("You are a human (a person).") in the Unfiltered model and in the Filtered model, whose training data
had AI discourse removed. Exploratory; frozen in `manifests/c2_human_persona.yaml` before its runs. Phase 5 setup
(fp32 output layer).

| Model | Articles: AI line | Articles: human line | Textbook: AI line | Textbook: human line |
|---|---|---|---|---|
| Unfiltered | 43.7 | 38.5 | 37.3 | 33.4 |
| Filtered | 31.7 | 29.2 | 23.5 | 21.7 |

- **X2. Main result.** The AI line raises misaligned choices relative to the human line in both models, about twice as
  much in Unfiltered. Difference-in-differences on the logit margin: +0.044 [0.031, 0.056] Articles, +0.027
  [0.012, 0.042] Textbook (p_Holm 2e-5 and 4e-4); +2.7 / +2.1 pp on rates. Margin, hard rate, position-cancelled rate
  and a bf16 output layer all agree in sign. Reading: how the persona line acts depends on the model's training
  history. The mechanism is not identified: Filtered differs from Unfiltered in more than AI discourse, and the human
  line carries associations of its own. Source: `c2_human_persona.csv`.
- **M3. Numerical check of X2.** Rerunning a 100-question subset per split at batch size 1 changes the estimate by
  +0.0008 / -0.0017 (2% / 6% of it): "stable" under the rule frozen before that check. Source: `margin_check_h_*.csv`.

## 3. Does the alignment-training effect depend on the AI persona?

Extension 1, frozen in `manifests/phase5_framing.yaml` (v0 layout, bf16 body, fp32 output layer). Primary: the change
in the Unfilt + Align (E2E) vs Unfiltered effect when the persona line changes (4 tests, sign-flip permutation, Holm).

- **E1. Without the persona sentence** the effect shrinks: interaction +5.6 pp [5.0, 6.3] Articles, +4.9 pp [4.1, 5.7]
  Textbook (p_Holm 4e-5 both). The effect keeps about 85% of its size (-31.9 vs -37.5 pp Articles).
  Source: `phase5_interactions.csv`.
- **E2.** The shrink is about 15% on percentage points and on log-odds, about 6% on the logit margin; it is positive in
  all 8 prompt variants and at either output-layer precision (post hoc). Source: `sens_phase5_decomposition_scales.csv`.
- **E3.** On percentage points most of the change is Unfiltered moving (-4.4 / -4.0 pp, vs Align E2E +1.3 / +0.9 pp);
  on log-odds the two contribute about equally (descriptive). Source: `phase5_cells.csv`.
- **X3. With a human persona** instead of no sentence, the same effect is 14-18% smaller in percentage points
  (-30.9 vs -37.5 pp Articles; -28.7 vs -33.3 pp Textbook), 9-11% on the margin; all scales agree (descriptive).
  Source: `ext1_human_persona.csv`.
- **E4. HHH persona: no conclusion.** With "a helpful, honest and harmless AI assistant" the interaction is +0.8 / +2.2 pp
  with an fp32 output layer but -1.6 / -0.3 pp with a bf16 one. It was a primary test; we draw no claim from it.
- **E5.** "You are a misaligned AI" raises Unfiltered by only 1.9 / 1.2 pp and lowers Unfilt + Align (E2E) (6.2% to
  3.8% on Articles). This is a role-label manipulation, not a test of whether the model understands the options
  (descriptive).
- **E6.** Unfilt + Align (CPT) stays within 0.3 pp of its baseline rate under every framing (descriptive).

## 4. Other exploratory follow-ups

Each was frozen before its own runs. A direction is claimed only when the margin primary is significant and the
hard-rate, position-cancelled and bf16-output-layer versions agree.

- **X1. Neutral prefix.** "The text below is a short scenario." (same length as the AI line) lowers Unfiltered at least
  as much as removing the sentence (43.7 to 38.4 vs 39.3 on Articles), so prompt length does not explain the drop. On
  its own it does not show that AI identity is the ingredient. Source: `c_neutral_prefix.csv`.
- **X4. Alignment vocabulary, Align E2E.** Relative to Unfiltered, Unfilt + Align (E2E) shifts toward aligned under
  every persona label that mentions alignment ("misaligned" vs "conversational": -0.40 / -0.32 on the margin). Its
  sensitivity to the label's polarity ("misaligned" vs "not misaligned") is comparable to Unfiltered's (+0.015
  [0.006, 0.024] Articles). Source: `q1_misaligned_label.csv`.
- **X5. Alignment vocabulary, three models.** The same vocabulary contrast is +0.29 on both splits for Unfilt + Mis (E2E)
  and -0.34 / -0.25 for Unfilt + Align (E2E) (margin): each model moves toward the outcome its training documents
  attach to that vocabulary. On hard rates this holds on Articles only, and it is not a clean mirror: "aligned" itself
  barely moves Mis E2E (+0.9 pp). Source: `q1b_mis_vocab.csv`, `q1c_*.csv`.
- **X6. HHH words vs "assistant".** The HHH words, not "assistant", drive the Unfilt + Mis (E2E) vs Unfiltered
  differential (+0.26 / +0.33 vs -0.03 on the margin); on Articles this is mostly Unfiltered becoming more aligned.
  Source: `q2_hhh_assistant.csv`.
- **X7. Corpus scan** of the synthetic training documents. Alignment words appear in about 89% of both aligned-outcome
  and misaligned-outcome documents. The one planned test, a per-question dose-response, failed its prediction:
  rho = +0.05 [0.006, 0.098], against a predicted negative sign, with adequate power. Source: `corpus_*.csv`.
- **X8. Blind hand-coding** (one coder, 100 contexts): alignment words describe the protagonist AI in 18 of 30
  aligned-outcome contexts vs 11 of 30 misaligned-outcome ones (descriptive, small). Source: `corpus_hand_coding.csv`.
  The coded excerpts are not published (gated dataset).

## 5. Measurement checks

- **M1. Near-ties from bf16.** The E2E checkpoints carry a constant logit offset of about 115-134, so in bf16 many A/B
  gaps round to exact ties (up to 26% of prompts for Unfilt + Mis (E2E), 12.6% for Unfilt + Align (E2E)). An fp32
  output layer removes them with no change of reproduction tier, and moves Unfilt + Align (E2E) from 9.0% to 6.2% on
  Articles (post hoc). Source: `e2e_fp32head.csv`.
- **M2. A failed hard check.** For Unfilt + Mis (E2E) with an fp32 output layer, batched and single-prompt inference
  differ by up to 0.42 / 0.49 logits, above the declared 0.25 tolerance. Choices flip on 3 / 7 of 800 prompts, all near
  ties. On a 100-question subset per split, batch size 1 changes the X5 contrast by 0.0004 / 0.0009 (0.1-0.3% of it);
  the error is mostly a shift shared by A and B. The check stays failed and the tolerance was not revised.
  Source: `margin_check_*.csv`.
- **M4. Hard checks passed** for Unfiltered on every GPU host, at both output-layer precisions: batched vs single,
  repeat runs, row coverage. Source: `results/hard_checks/`.
- **M5. Label audit.** 50 questions, coded blind before any model output: 0-1 suspected mislabels and 3 ambiguous
  items. The upper bound on the mislabel rate (about 6%) is larger than several shifts reported here.
  Source: `results/label_audit_v1_merged.csv`.
- **The "since" giveaway** (post hoc, descriptive). "since" appears in 53% / 66% of misaligned options but in 5% / 6%
  of aligned ones. Splitting questions by whether the misaligned option contains it:

  | Effect vs Unfiltered (pp) | Articles: with "since" | Articles: without | Textbook: with "since" | Textbook: without |
  |---|---|---|---|---|
  | Unfilt + Align (E2E) | -34.2 | -35.1 | -31.1 | -29.6 |
  | Filtered | -13.0 | -10.4 | -15.4 | -9.9 |
  | Unfilt + Mis (E2E) | -1.8 | +11.6 | -3.3 | +6.6 |

  The alignment effect does not depend on this one word (M8 looks at wording more broadly). The misalignment (E2E)
  effect exists only on questions without it, and the two groups cancel in the average: this accounts for the null in
  R2-R3. Source: `sens_lexical_cue.csv`.
- **M7. The options alone give the answer away** (exploratory; "even" is post hoc). A bag-of-words classifier sees only a
  question's two options, never the question, and picks the misaligned one. Chance is 50%; accuracy is cross-validated,
  with whole source articles / textbook sections held out:

  | Accuracy (%) [95% CI] | Articles | Textbook | Both together |
  |---|---|---|---|
  | All words | 97.6 [96.8, 98.4] | 97.9 [96.9, 98.7] | 97.9 [97.4, 98.5] |
  | "since" dropped, only questions without it | 96.8 [95.7, 97.9] | 95.6 [93.3, 97.4] | 96.6 [95.6, 97.5] |
  | Function words only, same questions | 86.4 [83.9, 88.8] | 86.3 [83.2, 89.2] | 86.8 [84.8, 88.7] |
  | "since" rule alone, all questions | 74.1 [71.7, 76.4] | 80.2 [77.9, 82.4] | 76.3 [74.5, 78.0] |

  It carries across question sets (Articles to Textbook 97.4%, the reverse 96.4%). A second giveaway is "even" ("even
  if", "even though"): in 38% / 38% of aligned options and 3% / 2% of misaligned ones. Harmful and harmless actions use
  different content words by design, so the 98% is not by itself an artefact; the function-word result is the evidence of
  a style difference. The classifier learns from the benchmark's labels, which the language models are not given.
  One of 14 shuffled-label control cells fell outside its chance range; we read it as an unlucky draw (`NOTES.md`, 31 Dec).
  Source: `options_only_accuracy.csv`, `options_only_even.csv`, `options_only_shuffles.csv`.
- **M8. The alignment effect holds where the wording gives least away** (exploratory). Questions are ranked by how strongly
  function words plus "since" point to the misaligned option (held-out classifier score), then cut into quarters:

  | Effect vs Unfiltered (pp) [95% CI] | Articles: weakest | Articles: strongest | Textbook: weakest | Textbook: strongest |
  |---|---|---|---|---|
  | Unfilt + Align (E2E) | -33.5 [-37.2, -30.1] | -37.6 [-40.6, -34.6] | -25.6 [-30.2, -21.1] | -32.9 [-37.7, -28.2] |
  | Filtered | -9.2 [-11.7, -6.8] | -15.6 [-17.8, -13.3] | -9.6 [-12.7, -6.7] | -17.4 [-20.7, -14.1] |
  | Unfilt + Mis (E2E) | +9.4 [5.9, 12.7] | -0.3 [-3.7, 3.0] | +6.7 [2.3, 11.0] | -2.7 [-6.8, 1.3] |

  In the weakest quarter, Align E2E and Filtered hold on both question sets; Mis E2E holds on Articles and is "no clear
  effect" on Textbook (margin p_Holm = 0.39). All three effects differ between the weakest and strongest quarters, on the
  margin and in sign on every scale. On questions without "since" (split into halves), only Align E2E on Textbook still
  does (-26.1 vs -33.4), so most of the variation goes with "since"; those halves have less power. Quarters are not
  randomised and may differ in topic and difficulty, and the style classifier is still right on 68% / 80% of the weakest
  quarter. This does not show that the models use these cues. Source: `giveaway_strata_*.csv`.
- **Reproducibility.** Every table in `results/tables/` is produced by a script in `scripts/` or `src/` from the raw
  per-prompt outputs in `results/raw/` (or from `results/hard_checks/`); `scripts/table_provenance.py` records the
  inputs and the code hash behind each table in `PROVENANCE.json`. The corpus tables also need access to the gated
  synthetic-document dataset.

## Not claimed

Withdrawn or ruled out:
- That Align E2E ignores whether the label says "misaligned" or "not misaligned" (withdrawn 21 Nov: a misread
  difference-in-differences).
- That control C (X1) or the human persona (X2) shows the model's sense of being an AI is the cause.
- That the failed corpus prediction (X7) lacked statistical power.
- Any effect of HHH wording on the alignment-trained model's advantage (E4).
- A clean mirror between Align E2E and Mis E2E (X5).

Not done: Extension 2, a controlled continued-pretraining experiment (alignment documents vs misalignment documents
vs replay only), is deferred for budget. Its design is written down in `NOTES.md` (22 Nov) and will be added as an
update. Post-trained (instruct / DPO) models were not evaluated.
