ROLE: adversarial reviewer of DRAFT follow-up research protocols, before anything is frozen or run. Find design
flaws, confounds, wasted spend and better alternatives. Read-only: do not modify any file.

Read proposals/20261118_followup_protocols.md (the protocols), then for context CLAUDE.md, the 2026-11-18 entries at the
end of NOTES.md, results/audits/20261118_crossexam/SYNTHESIS.md, configs/framings.yaml, manifests/phase5_framing.yaml,
manifests/c_neutral_prefix.yaml, results/tables/phase5_cells.csv and results/tables/sens_*.csv. You may inspect
results/raw/*.parquet and src/ to check feasibility claims.

For each protocol (Q1, Q2, Q3.1–3.4) answer:
1. Does the design actually discriminate between its stated hypotheses? Name any hypothesis pair it cannot
   separate, and missing hypotheses that would produce the same pattern (e.g. regression to the mean, floor
   effects near 0-6%, position bias, tokenization/length differences between prefixes, the prefix changing which
   option the base model continues, label noise).
2. Confounds in the prefix grids: length, grammar ("a" vs "an"), "artificial intelligence (AI)" vs "AI" frames,
   negation handling by base models, choice of adjectives (are they balanced in valence and frequency?), Textbook
   only vs both splits, number of models, multiplicity across ~45 cells. Propose a better minimal grid if one exists.
3. Statistics: what should be primary vs exploratory; what estimand and test; how to avoid forking paths given
   these follow up post hoc findings; power (Textbook n=1503; effect sizes of 1–9 pp).
4. Q3 validity: does each ladder rung measure "deployed behaviour" or something else? Judge design risks
   (judge bias from same-family training, rubric leakage, judges rewarding refusals or incompetence, agreement
   threshold choice), parser risks, competence controls, contamination of external sets, whether 6.9B DPO models
   can produce meaningful open-ended answers at all. Is 3.1's reduction to 2 system prompts sensible?
5. Cost and sequencing: are the estimates plausible (vLLM throughput for a 6.9B GPT-NeoX model on one A100;
   judge token counts)? What is the cheapest sequence that answers the most important question first? What
   should be cut?
6. Anything that should be decided/frozen before running each protocol.

Output markdown: per protocol, numbered findings with severity (critical / major / minor), evidence, and a concrete
fix; then a recommended revised plan (ordered, with costs) in under 300 words.
