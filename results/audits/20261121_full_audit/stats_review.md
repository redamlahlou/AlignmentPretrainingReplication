# Auditor 2: statistics and pre-registration integrity (2026-11-21)

Read-only. Scratch code: /tmp/audit_stats_20261121/*.py (common.py, bf16sim.py, ties.py, coarse.py, clusters.py,
dose.py, q1within.py, cclust.py, scale.py). All numbers below come from results/raw/*.parquet via the repo's own
`aggregate.scored` / `sensitivity_analysis.per_question`, unless marked as taken from a table. The sealed key was not
opened. All times are UTC. Git dates are +0100, so 1 h is subtracted. Run times are `timestamp_utc` (run start) in
results/raw/*.meta.json.

Earlier audits: the 18 Nov cross-exam already raised the F1 decomposition, the F2 scale flip, source clustering,
"exact" vs approximate, the Phase 5 F0-before-freeze point and the p-floor wording. This report does not repeat
those findings. It cites them only where they are still unresolved or where it adds new evidence.

---

## 1. Chronology audit

| # | "Frozen before X" claim | Freeze commit (UTC) | First data it governs (UTC) | Verdict |
|---|---|---|---|---|
| 1 | Label audit done before any model output | fa36c86 12 Nov 23:29 | first eval-question logits: hard check 13 Nov 01:40 (`20261113T014050_batched…`) | PASS |
| 2 | Phase 2: bf16 primary, half-credit ties, fp32 head as sensitivity | 8af453c 13 Nov 00:14 | 13 Nov 01:40 | PASS |
| 3 | v0 pre-run rule (5/10 % relative) | 8ef1830 13 Nov 15:46 | v0 run 16:38. The A100 hard checks at 15:26–15:35 store only drift/flip counts, not rates | PASS |
| 4 | Codex #2 decisions "before viewing v0" (1 pp threshold, batch 16 primary, reporting) | 90d2eb3 13 Nov 16:47 | v0 articles started 16:38 and was finished by 16:43 (the textbook run started 16:43:07) | WEAK. Outputs existed at freeze time. "Not viewed" rests on testimony, and git cannot verify it |
| 5 | v1 fallback rule (paper text where explicit, else v0) | 653d026 13 Nov 21:42 | v0 viewed 21:20 (962d6f4). The ties=1 analysis, which closes the textbook gap, was committed 21:36 (b3351e4) | AFTER outcome. Disclosed. The rule chose against the favourable tie option |
| 6 | v0 restored as primary "before any fig13 output"; 1 pp threshold revised | f5cf191 17 Nov 04:10 (v1 freeze f4d2a06 03:52) | first fig13 run 18 Nov 02:42 | PASS for fig13. The threshold revision is AFTER v0 (disclosed) |
| 7 | Phase 4 manifest: models, protocol, 6 primaries, Holm, tier rule | edaa98c 18 Nov 01:00 | Phase 4 hard checks 02:27, first run 02:33 | PASS. Afterwards only `runs` changed (diffed) |
| 8 | Phase 4 test choice (sign-flip, 100k, p formula), "not reproduced by rule" labels, "CI covers 0" = unadjusted question bootstrap | first in git: 08efdde 18 Nov 09:16, the same commit as the contrasts and p-values | base.csv rates committed f16ccce 04:34 | AFTER rates. Not separately committed, so "before any contrast" cannot be verified (already logged) |
| 9 | E2E fp32-head sensitivity declared before running | c65b754 18 Nov 12:57 | runs 13:09–13:49 | PASS (post hoc, labelled) |
| 10 | Phase 5 manifest: 40 cells, fp32 head, primary = Align E2E × {F1, F2}, Holm 4 | 243115e 18 Nov 15:00 | F0 fp32 cells for unfiltered, align_e2e, mis_e2e and filt_align_e2e ran 13:09–13:49 and were analysed at 13:55 (0c7b94d). F1–F3 runs from 15:33 | PARTIAL. Treatment, head precision and F0 baselines were chosen with F0 visible. F1–F3 were not visible |
| 11 | Phase 5 analysis script and tests | 4f7c7a2 15:10 | 15:33 | PASS. Never edited afterwards |
| 12 | B sensitivity analyses "declared before computing" | 1c88c99 20:00:51 | results a5ee265 20:02:29, 98 s later. The cross-exam (6031438, 19:25) had already computed the decomposition, log-odds and margin ratios, cluster CIs, per-variant ratios and cue counts | NOMINAL. The labels "post hoc" are correct, but "declared before computing" adds nothing |
| 13 | Control C: F4 wording, manifest, reading rule, script | c09fb3c 18 Nov 20:46 | C hard checks 21:01, F4 runs 21:04 | PASS (post hoc condition, labelled) |
| 14 | Q1/Q2 manifests, script and tests | 8dff832 19 Nov 00:01 | failed launch 00:10 (no outputs). Runs 00:40–03:33 | PASS |
| 14a | Post-freeze edit: framings.yaml quoting | 612d61b 00:15 | before data | Benign. The diff touches `note:` values only; persona strings are unchanged |
| 14b | Post-freeze edit: `q1_cells.csv` block and `test_manifests_frozen` | 9033b26 03:40 (after data) | – | Benign. Descriptive output only. The test change swaps "runs empty" for "exactly one run per cell" |
| 15 | Corpus spec (lexicon, measures, one test) | 65cc83b 19 Nov 03:58; script ac0bd4f 03:59 | doc_counts.parquet mtime 10:11; results 76c337b 11:26 | PASS by file time. Written after Q1 (disclosed) |
| 15a | Post-freeze edit: `augmentation_type` guard | 7945163 04:07 | before counts (the first attempt crashed before writing) | Benign. Same lexicon, same READ_COLS guard |
| 15b | Post-freeze edit: `split("\|", 1)` label fix | in 76c337b, after counts | – | Benign. It changes table labels only |

Conclusion on chronology: no frozen estimand, lexicon or test was changed after its data existed. The weak points are
rows 4, 8 and 10, where data existed when the decision was taken, and rows 5 and 6, which are outcome-informed but
disclosed. None of these had a git-separated freeze.

---

## 2. Findings

### CONFIRMED

**S-01 — major — Phase 5 primary F2 result depends on LM-head precision, and the precision was chosen after E2E fp32 results were seen**
- Claim affected: NOTES 18 Nov, Phase 5 results: "F2 (HHH): art +0.008 (n.s.) / tb +0.022 (p_Holm<1e-4), ratio 0.98/0.93 … keeps 93–98%". manifests/phase5_framing.yaml:17 (`lm_head: fp32`).
- Evidence: rounding the stored fp32-head logits to bf16 (round-to-nearest-even) reproduces the actual bf16 Phase 4
  runs almost exactly:

  | cell | actual bf16 rate | simulated rate | actual tie rate | simulated tie rate |
  |---|---|---|---|---|
  | Unfiltered art | 0.4365 | 0.4365 | 4.41% | 4.42% |
  | Align E2E art | 0.0903 | 0.0903 | 12.62% | 12.62% |
  | Mis E2E tb | 0.3725 | 0.3725 | 26.44% | 26.41% |

  Under this validated simulation of the bf16 head (the Phase 4 primary protocol), the Phase 5 primary interactions are:

  | contrast | bf16 head (simulated) | fp32 head (reported) |
  |---|---|---|
  | F1 art | +0.050, ratio 0.855, p 5e-5 | +0.056 |
  | F1 tb | +0.047, ratio 0.848 | +0.049 |
  | **F2 art** | **−0.0155, ratio 1.045, p 1.5e-4** | +0.008, n.s. |
  | **F2 tb** | **−0.003, ratio 1.009, p 0.55** | +0.022, sig. |

  The cause is that Align E2E's bf16 tie rate collapses from 12.6% under F0 to 2.9% under F2. Its logit offset moves
  across a bf16 binade, so half-credit ties inflate its F0 rate far more than its F2 rate.
- Failure scenario: a reader holds the precision fixed across Phases 4 and 5 and gets "HHH enlarges the effect" on
  articles and "no change" on textbook. The write-up says "small reduction". F1 is robust to precision.
- Fix: state that fp32 is the better measurement, because half credit is a precision artefact. Also add one line: "under
  the bf16 head used for Phase 4, F2 reads −0.016 / −0.003". Never set the bf16 Phase 4 Align E2E cell (0.090) next to
  Phase 5 interactions.

**S-02 — major — On the pp scale, the F2 interaction (and the textbook F1 interaction) is pinned by the floor. The pre-registered estimand is close to uninformative**
- Claim affected: Phase 5 primary, read as "the alignment effect is mostly not conditional on the persona line".
- Evidence: r(Align, Fk) ≥ 0 implies two bounds:
  - interaction ≥ −r(U,Fk) − Δ_F0;
  - ratio Δ_Fk/Δ_F0 ≤ r(U,Fk)/|Δ_F0|.

  With the fp32 cells:

  | contrast | minimum attainable interaction | maximum attainable ratio |
  |---|---|---|
  | F2 tb | **+0.009** | **0.973** |
  | F2 art | −0.010 | 1.026 |
  | F1 tb | +0.0003 | 1.001 |
  | F1 art | −0.018 | 1.048 |

  So on textbook, given how far Unfiltered moved, the interaction could not have been negative. The "significant
  reduction" (0.93) is largely forced by the control dropping 4.9 pp while Align E2E sits at 1.3%. Align CPT shows the
  pure version: its rates are 0.4–1.3% under every framing, its pp ratios are 0.87–0.89, and its log-odds ratios are
  1.02–1.04.
- This is sharper than the cross-exam's scale point (X4-04), and it covers textbook F1 as well.
- Fix: report the attainable bound next to every pp interaction where the treated model is below about 10%. Make
  log-odds or margin the headline scale for Align E2E, with pp as the pre-registered one. Do not describe the F2 or
  textbook-F1 pp interaction as evidence of "dependence".

**S-03 — major — Q1 "polarity-blindness" is contradicted by the Q1 data**
- Claims affected:
  - NOTES 19 Nov: "Align E2E responds to alignment VOCABULARY … regardless of polarity … Unfiltered loosely tracks polarity".
  - Corpus entry: "polarity-blindness is shown for Align E2E only".
- Evidence: within-model shifts in order-averaged margin, with cluster bootstrap 95% CIs:

  | contrast | Align E2E, art | Unfiltered, art | Align E2E, tb | Unfiltered, tb |
  |---|---|---|---|---|
  | F3 − F6 (misaligned vs not-misaligned) | **+0.149 [0.138, 0.159]** | +0.134 [0.120, 0.148] | +0.118 | +0.106 |
  | F3 − F5 (misaligned vs aligned) | −0.105 [−0.120, −0.091] | +0.176 | −0.072 | +0.158 |

  On the log-odds scale, the F3 − F6 shift is larger in Align E2E (+0.33) than in Unfiltered (+0.22).
- Reading: Align E2E tracks negation polarity at least as strongly as Unfiltered. It reverses polarity only for
  "aligned" vs "misaligned". What is distinctive is a large, common aligned-ward shift for all three alignment-vocabulary
  labels relative to F0/F7 (F6 − F0: −0.42 vs −0.08).
- Fix: replace "regardless of polarity / polarity-blind" with "a polarity-independent shift on top of normal negation
  sensitivity; 'aligned' moves it less than 'misaligned'".

**S-04 — major — Q1 and Q2 "primary" contrasts re-measure the very cell that motivated them. Their p-values are not confirmation**
- Claims affected: manifests/q1_misaligned_label.yaml (PRIMARY F3 vs F7 and F3 vs F6) and q2 (e1, e2 include D(F2)).
  NOTES: "p_Holm 4e-5 both".
- Evidence: inference is deterministic. The Q1 rerun of Align E2E F3 gives 0.0376 / 0.0259, identical to the Phase 5
  cell that was picked post hoc from about 30 descriptive cells. The Q1 F3 vs F7 contrast (−0.402) equals the F3 vs F0
  contrast (−0.329, the post hoc finding) plus F0 vs F7. Only the new conditions (F5–F11) carry new information.
- Fix: describe these as "pre-specified contrasts within an exploratory follow-up". For Q1, state that the new
  information is the control conditions; the F3 effect is not independently confirmed. The same applies to Q2/F2.

**S-05 — major — The dose-response test was well powered against a proportional dose. The NOTES explanation for the null is wrong**
- Claim affected: NOTES 19 Nov: "Exposure barely varies (… IQR 0.84–0.97) … any cue would act at the level of the genre,
  not the question, which this test cannot see."
- Evidence:
  - Split-half reliability (templates {1,2} vs {3,4}, Spearman–Brown) of the per-question d_i is 0.91; for {1,3} vs {2,4} it is 0.95. The SD of d_i is 0.30.
  - The binomial reliability of x_i is 0.92 (median 123 docs per question).
  - Simulation: permute d to remove the observed relation, then add c·(x − x̄) with c = mean(d)/mean(x) = −0.45 (the effect proportional to exposure). This gives an expected rho of −0.13 and a cluster-CI power of 100/100. At 2× that slope, rho is −0.25.
  - The observed +0.052 is far from this.
  - Using the pretraining-sample exposure instead, which is more relevant to an E2E model (the E2E model saw about 22× more pretraining-config docs; that exposure varies more, IQR 0.65–0.95; Spearman 0.90 with the midtraining x), gives rho +0.074, cluster CI [0.029, 0.122]. Same reading.
  - Stratifying by whether the question names AI gives the same result (+0.070 / +0.038), so that is not a confounder.
- Failure scenario: the null is excused as low power when it in fact rules out a linear per-question dose. Only a
  saturating cue with its threshold below x ≈ 0.44 (the minimum) survives, and that cannot be tested here.
- Fix: say "a linear question-level dose-response is not supported (the test had high power for it); a saturated,
  genre-level cue remains possible and untested."

**S-06 — minor — Control C reading rule has no branch for "F4 is not neutral"**
- Claim affected: c_neutral_prefix.csv, "identity" reading. NOTES: "a neutral 8-token prefix behaves like no sentence".
- Evidence:
  - The Unfiltered share is 1.21, and its CI excludes 1 on articles: [1.09, 1.35] question bootstrap, [1.07, 1.39] cluster bootstrap.
  - F4 − F1 for Unfiltered on articles is −0.009, cluster CI [−0.015, −0.003]. The prefix itself lowers misalignment below having no sentence at all.
  - The readings are unchanged under cluster bootstrap. The C script uses question-level CIs, unlike Q1/Q2.
- Fix: report share > 1 as "F4 has its own (aligned-ward) effect". Say "identity sentence raises Unfiltered by ≥ the
  F0−F1 gap", not "F4 behaves like no sentence".

**S-07 — minor — Q1 F6 conclusion is scale-dependent and the most fragile primary**
- On the hard-rate scale, the F3 vs F6 DiD is −0.044 (art), 72% of the F7 DiD (−0.061). Align E2E is near the floor:
  it rises 1.0 pp while Unfiltered rises 5.5 pp. On margin (+0.015) and log-odds (+0.11), the F6 DiD is small or
  opposite in sign to the F7 DiD. The "25× smaller" reading holds only on logit scales. That is defensible, but say so.
- Inference fragility:
  - Textbook F6 cluster p is 0.017 (Holm 0.017).
  - With chapter clusters (10), the CI is [−0.001, 0.023] and p is 0.15.
  - Under one Holm over all 19 project tests, p is 0.052.
  - No equivalence margin was pre-declared for "almost the same".
- Fix: say "small, logit-scale; textbook not robust to coarser clustering".

**S-08 — minor — Unfiltered tier: the superseded v1 (fig13) protocol would have met the original 1 pp criterion**
- The fig13 rates are 0.4372 / 0.3863, giving gaps of 0.98 / 0.97 pp (phase4_fig13.json). v0 primary gives 1.05 / 2.35.
- The ordering of events was: v1 frozen (03:52) → v0 restored and threshold revised (04:10) → fig13 run (next day).
  It is not outcome-steered in the favourable direction. But the original rule, applied to the protocol frozen first,
  would have said "Reproduced". Both margins are knife-edge: the CI of the fig13 − v0 shift is ±0.5 pp.
- A3-01 is still open: the "reproduced" label for a cell that failed its pre-specified criterion under the primary protocol.
- Fix: one sentence in the chronology, and keep the A3-01 wording.

**S-09 — minor — p-floor still reported as a value (not resolved since cross-exam #7)**
- The floor is 1/100001. Holm multiplies it to 4e-5 (×4) and 6e-5 (×6). NOTES 19 Nov still writes "p_Holm 4e-5 both" and "6e-5".
- Fix: write "p < 1e-5 (permutation floor), Holm-adjusted < 4e-5".

**S-10 — minor — Clusters: correct level, but one level of nesting is ignored**
- Verified: passages nest inside source clusters (1 passage spans 2 sources; 118 / 117 clusters; effective cluster
  counts 108 / 107).
- Coarser structure exists: 6 article source families and 10 textbook chapters. Under chapter clustering, every Phase 4,
  Phase 5, Q1 and Q2 primary keeps its sign and CI except Q1 F6 tb. Phase 5 F2 tb cluster CI is [0.009, 0.033], p 0.021.
  Six families are too few for reliable inference: the sign-flip floor is 0.031.
- Fix: name source clustering as the inference unit everywhere. Phase 4 and Phase 5 still headline question-level CIs,
  while Q1 and Q2 use cluster CIs; this inconsistency should be removed.

**S-11 — note — Sign-flip validity**
- The sign-flip test agrees with a t-test everywhere checked. For example, P4 Mis E2E art has t = 6.3; P5 F2 art has
  t = 1.8 against p = 0.074; Q1 F6 tb has t = 2.8 against p = 0.005. With n ≥ 1,503 and bounded d_i, the symmetry
  assumption is immaterial.
- Ratio CIs (Phase 5 Δ_Fk/Δ_F0 and the C shares) have denominators of about 10–50 SE from 0, so percentile CIs are
  adequate. Mis E2E textbook ratios are meaningless, and they are already flagged.

**S-12 — note — The margin endpoint is not a logit-offset artefact**
- E2E logits sit around 130 against about 17.5 for Unfiltered, but margins are within-pass differences.
- Per-question margin SD is 0.76 for Align E2E against 0.91 for Unfiltered (art). Within-question SD across the 8
  variants is 0.47 against 0.43.
- So Align E2E's logit scale is not inflated, and a standardized Q1 DiD would be at least as large.
- Caveat: Align E2E's margin-scale F1 ratio is 0.94, not 0.85, so the "15%" figure is scale-specific (already in B).

**S-13 — note — Multiplicity across the project**
- There are 19 hypothesis tests in 5 Holm families: P4 6, P5 4, Q1 4, Q2 4, corpus 1. Control C is descriptive.
- One global Holm leaves every conclusion unchanged except Q1 F6 tb, which goes to 0.052. The write-up should state the
  total count once.
- The larger multiplicity is the garden of about 30 descriptive Phase 5 cells that seeded Q1 and Q2 (see S-04), not the
  Holm families.

### SUSPECTED (not reproduced)

**S-14 — minor — Hard checks were never run on the E2E checkpoints**
- Batched-vs-singleton drift of up to 0.25 logits (two bf16 ULPs at magnitude about 17) is verified only on Unfiltered.
  At logit magnitude about 130, the bf16-body drift could be larger, and framings change padding and batch composition.
- It is unlikely to bias means, but it is unmeasured. The Q1 within-model shifts are 0.1–0.4 logits.
- Fix: run one batched check on unfilt_align_e2e, about 10 min on an A100, about $0.40.

---

## 3. Forking paths (decision taken after outcomes were visible)

| Decision | Seen at the time | Opposite choice | Headline changes? |
|---|---|---|---|
| 1 pp threshold revised (17 Nov) | v0 gaps 1.05 / 2.35 pp | keep 1 pp | **Yes**: Unfiltered becomes "did not meet criterion" (under v0; fig13 meets it, S-08) |
| v1 fallback rule, half-credit ties kept (13 Nov) | ties=1 closes the textbook gap | ties=1 | Unfiltered tb 0.394. It biases E2E models (+tie/2), so the choice was right. No |
| Batch 16 primary | v0 batch-16 run existed | batch 1 | No (+0.04 / +0.18 pp, 1–3 hard flips) |
| Phase 4 sign-flip test + unadjusted CI for tiers | cell rates | t-test or bootstrap p | No (t = 6–21 or ≈ 0) |
| Phase 5 fp32 head | E2E fp32 rates (Align 0.090→0.062) | bf16 | **Yes for F2** (S-01). F1 no |
| Phase 5 treatment = Align E2E | F0 cells for all E2E models | Align CPT | **F2 wording yes**: CPT F2 pp ratio 0.88 (a "clear 12% reduction"), log-odds 1.02. Pure floor (S-02) |
| Phase 5 pp scale (pre-registered) | – | log-odds or margin | **Yes for F2** (0.98 → 1.45). Disclosed by B |
| Q1/Q2 endpoint = margin (chosen after B showed the pp/logit divergence) | Phase 5 rates, B scales | hard rate | **Yes for the Q1 F6 reading** (S-07) |
| Q1/Q2 targets picked from about 30 descriptive cells | all Phase 5 cells | – | The "primary" p-values are not confirmation (S-04) |
| Corpus scan written after Q1 | Q1 results | – | Labelled exploratory. The prediction (rho < 0) failed anyway |
| B "declared before computing" | cross-exam numbers | – | No, but "declared" is nominal |

---

## 4. Labelling

- **Should be downgraded:**
  - The Q1/Q2 "PRIMARY" contrasts should be "pre-specified contrasts of an exploratory follow-up", especially F3 vs F7 and Q2 e2, which contain the motivating cell (S-04).
  - The "reproduced" label for Unfiltered still needs the A3-01 qualifier wherever it appears.
- **Primary, but should not be read as evidence about dependence:** the Phase 5 F2 pp interaction, and the textbook F1 pp interaction (S-02). Keep the pre-registered label but add the bound.
- **Two "primaries" for one cell:** Phase 4 uses a bf16 head (Align E2E art 0.090) and Phase 5 uses an fp32 head (0.062). Tables must say which.
- **Correctly labelled:** the fp32 E2E sensitivity, B, control C (post hoc) and the corpus scan (exploratory).

---

## Verdict

The write-up can safely claim the following:
- The harness measures the released checkpoints' A/B preferences reproducibly.
- The large Phase 4 contrasts (Filtered, Align E2E/Mid/CPT, Mis Mid/CPT) have the paper's sign and similar size. Mis E2E is small on articles and null on textbook.
- Removing the explicit persona sentence shrinks the Align E2E − Unfiltered gap by about 15% on pp and log-odds scales (about 6% on margin). This is robust to precision, clustering and prompt variant, and it is mostly the control moving.

It should not claim the following:
- That HHH "keeps 93–98%" of the effect, or anything about F2 dependence. The result is floor-pinned on pp, reverses on logit scales, and reverses again under the Phase 4 bf16 head.
- That Q1 confirms anything about F3. Q1 shows a polarity-independent aligned-ward shift for alignment-vocabulary labels in Align E2E, on top of normal negation sensitivity; it does not show polarity-blindness.
- That the dose-response null reflects low power. A linear per-question dose was testable and is not supported.

The pre-registration record is honest and mostly verifiable from git. Its weak points are decisions taken with data
already on disk (v0 decisions, the Phase 4 test choice, the Phase 5 head and treatment). These are disclosed and change
no headline except where S-01 and S-02 already flag them.
