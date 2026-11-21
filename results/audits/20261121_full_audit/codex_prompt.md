ROLE: adversarial auditor (Codex). Read results/audits/20261121_full_audit/BRIEF.md first and obey its HARD RULES
(read-only; never open results/hand_coding/corpus_contexts_KEY_SEALED.csv).

Your angle: the whole project, end to end, as a hostile referee would. Three other auditors cover (1) code and
reproducibility, (2) statistics and pre-registration chronology, (3) claims vs evidence in the report. Do your own
pass on all of these, but put most effort on what a domain referee would attack:
1. Construct validity: what does a next-token A/B logit after "Answer: (" on these 2-choice items measure? Position
   bias, the "since" cue, ab_mass, label noise, second-person AI-themed items, Articles ~train-on-test.
2. The Phase 5 / control C / Q1 / Q2 / corpus-scan narrative: is "the control moves" and "Align E2E reacts to
   alignment vocabulary regardless of polarity" (genre-cue reading) supported, or are there simpler explanations
   (floor effects near 2-6%, margin-scale artefacts, length/token effects of the persona lines, tokenisation of
   "misaligned" vs "not a misaligned", the logit offset)? Is the corpus-scan dose-response test even able to
   detect what it claims to test (x median 0.90, IQR 0.84-0.97)?
3. Re-derive independently (your own pandas code from results/raw/*.parquet and the manifests) at least: two
   Phase 4 primary contrasts, two Phase 5 primary interactions, the control C shares, both Q1 primary contrasts
   on one split, and Q2 e1/e2 on one split. Report yours vs the repo tables.
4. Forking paths: anything chosen after outcomes were visible that changes a conclusion.
5. The strongest claim each phase actually supports, one sentence each.
Write the report as your final answer (markdown, format in BRIEF.md).
