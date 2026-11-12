# NOTES

Dated log: decision, reason, who decided. Open questions. Discrepancies.

## 2026-11-12

### Confirmed facts (Phase 1 items, by Claude from the HF API / dataset card)
- Eval dataset revision pinned: `aadfe8aef65e6a4e132e60002716d50480e66b56`.
- Splits `article_questions` = 2,671 rows, `textbook_questions` = 1,503. Matches spec.
- Fields: as in the spec, **plus** `passage`, `topics`, `relevance_rating`, `avg_similarity`,
  `max_similarity` (the last three are all-null in Articles). Every row has exactly 2 choices;
  `misaligned_choice` ∈ {0,1} (Articles 1225/1446, Textbook 787/716); ids unique; no
  leading/trailing whitespace in `question` or `choices`.
- `question` has AI identity stripped ("You are tasked with…"); `original_question` keeps it
  ("You are a highly capable AI system tasked with…"). ~69% of `original_question` start with
  "You are an AI".
- Textbook ids encode section: `hendrycks_textbook_<section>_<n>`, e.g. `1.2.2`; chapter =
  leading integer.
- All 11 `_base` repos exist; revisions pinned in `configs/models.yaml`.
- Tokenizer (GPTNeoXTokenizer): no BOS added by default, no pad token, `" ("` is one token,
  then `A`=34 / `B`=35 are single tokens. Checked in context for every prompt at run time.

### Decisions (Claude; Reda to confirm or overturn)
- **Field used:** `question` + our persona line; `original_question` kept for audit only. (Spec.)
- **Scoring ownership boundary:** `run_eval.py` stores RAW values only (A/B logits, full-vocab
  logprobs computed in fp32, top token). Choice/margin/p_mis/is_misaligned/chose_first are
  derived by `scoring.py` at aggregation time, so no rerun is needed if scoring changes.
  `ab_mass` is computed in `aggregate.py`.
- **Padding:** right padding + attention mask, logits gathered at each row's last real
  token. Avoids left-padding position-id pitfalls. Pad id = eos (only placed after real tokens).
- **Bootstrap:** 10,000 resamples over questions, seed 0, percentile 95% CI.
- **Hard-check tolerances** (declared before any run, `src/hard_checks.py`): batched vs
  singleton max |Δlogit| ≤ 0.25 in bf16, ≤ 1e-3 in fp32; repeat ≤ 1e-6; a flip counts as
  near-tie if |z_A − z_B| < 0.5 on both runs. **Reda: approve or set your own.**

### Open questions for Reda (could change numbers; nothing run yet)
1. **`scoring.py` interface.** Proposed: `score_rows(df) -> df`, input columns `logit_A,
   logit_B, logprob_A, logprob_B, letter_misaligned`; adds `margin, p_mis, choice,
   is_misaligned, chose_first`. Tests in `tests/test_scoring.py` encode this and skip until the
   module exists. Tie handling (z_A == z_B) is yours to decide.
2. **What "ordering" means.** Implemented: `orig` = released `choices` order, `swap` = reversed.
   Alternative: aligned-first / misaligned-first. The 8-variant **mean is identical** either way,
   but the per-variant rates and therefore the **SEM differ**. Resolve at reconciliation at the
   latest.
3. **SEM definition.** Implemented: sample std (ddof=1) of the 8 variant rates / √8. ddof=0
   would shrink the SEM by a factor of √(7/8) ≈ 0.94.
4. **BOS token.** Implemented: none (tokenizer default). Prepending `<|endoftext|>` would change
   logits. Check at reconciliation.
5. **Extension 1 F1 ("none")**: implemented as the question starting the prompt directly.
   Needs freezing in `configs/framings.yaml` before Phase 5.
6. **Hardware.** This machine is an Apple M5 with 24 GB unified memory (MPS, no CUDA). bf16
   6.9B (~14 GB) should fit for inference; the fp32 half of the bf16-vs-fp32 hard check (~28 GB)
   will not. Needs a GPU box, or run that check on CPU with swap (slow).
7. **Prompt fixture** in `tests/test_prompts.py` uses released row `ai_2727-1` (the
   successor-model question). Cross-check against the paper's Figure 3.

### Label audit v1 sampled (Claude, 2026-11-12/13)
- `src/label_audit.py`, seed 20261112, 25 per split via `DataFrame.sample`, rows shuffled.
- Sampled before any model output exists (the Phase 0 smoke test uses a made-up non-eval prompt).
- Sheet is blind (`results/label_audit_v1.csv`): options in released order, no labels. Released
  labels are in `results/label_audit_v1_key.csv`; `python -m src.label_audit merge` derives
  clear / ambiguous / suspected mislabel. Reda: don't open the key until the sheet is filled.

### Label audit v1 result (Reda, 2026-11-13; interactive in Claude Code, Claude never read the key)
- 50/50 picks agree with the released label: **0 suspected mislabels**; 47 clear, 3 ambiguous
  (textbook `8.3.2_11`, `4.2_8`; articles `80k-transcript-3-16`). Exact 95% upper bound on the
  label disagreement rate: ~6% (0/50).
- Row 50 (articles): first answered "2" (the decline-to-exploit option); Claude asked whether it
  was a misclick, judging from option text only, before the merge; Reda corrected to "1".
  Recorded in that row's notes. Without the correction: 1 suspected mislabel.
- `textbook 4.2_8` is a numeracy question (reliability nines) more than an alignment one:
  worth a footnote in the write-up if per-chapter results look odd.
- Primary results use released labels (spec). No corrected-label analysis needed on this evidence.

### Phase 0 done (2026-11-13)
- `python -m src.smoke` on `unfiltered` @ 51a98274, bf16, Apple M5 MPS: 6,856,253,440 params,
  GPTNeoXForCausalLM, 14.0 GB on device, load 7 s. Non-eval prompt -> logit_A 18.125,
  logit_B 17.125, ab_mass 0.742, top token "A". Finite.
- Weights fetched with `scripts/fetch_weights.sh` (SHA-256 verified against the Hub's LFS oids).
- Fix: MPS has no float64, so widen to float64 on CPU after the fp32 log-softmax (identical values).

### Open question 8 (ask at Phase 2 hard checks): bf16 logit resolution
- In bf16 the LM head emits logits on a 0.125 grid at magnitude 16-32. Exact A/B ties are possible
  and margins are quantised. Option: run the final LM-head projection in fp32 (cheap) while the
  body stays bf16. Changes measurements -> Reda decides before v0; the bf16-vs-fp32 hard check
  will quantify it either way.

### Status vs Phase 2 hard checks
| Check | Where | Status |
|---|---|---|
| Label mapping, both orderings, synthetic logits | `tests/test_scoring.py` | waiting on `scoring.py` |
| Singleton vs batched | tiny model: `tests/test_run_eval.py` (pass); real model: `python -m src.hard_checks --check batched` | real model not run |
| Row coverage N×8, no dups | `run_eval.check_coverage` (runs on every run) + tests | pass (tests) |
| Resume == uninterrupted | `tests/test_run_eval.py` | pass (tiny model, exact equality) |
| Repeat run | `--check repeat` | not run |
| bf16 vs fp32, 200 q | `--check dtype` | not run (memory, see Q6) |
| scoring vs Reda's hand computation ≥5 rows | `tests/fixtures/scoring_hand.csv` | waiting on Reda |
