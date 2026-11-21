# Full audit, 2026-11-21 — shared brief for every auditor

You are auditing an independent replication + extension of "Alignment Pretraining" (arXiv:2601.10160v2) before its
public write-up (GitHub + LessWrong, 16 Dec). Find what is WRONG, FRAGILE or OVERCLAIMED. Do not praise.

Scope = everything to date: Phase 0-3 harness + v0 freeze; Phase 4 base-matrix reproduction; Phase 5 framing
extension (F0-F3); control C (F4); Q1 (misaligned-label controls F5-F8) and Q2 (HHH x assistant, F9-F11);
corpus scans + Q1 per-question breakdown (scripts/corpus_scan.py). Extension 2 is deferred (design only).

Read first: CLAUDE.md (rules + spec), NOTES.md (dated decision log), INFRA.md, manifests/*.yaml,
configs/*.yaml, src/, scripts/, tests/, results/tables/, proposals/, earlier audits in results/audits/
(20261117_codex_audit3.md, 20261118_crossexam/) — check whether their findings were actually resolved, do not
just repeat them. Raw data: results/raw/*.parquet (+ .meta.json). git log is the authoritative chronology.

HARD RULES
- Read-only on the repo. Do not edit, commit, push or delete anything. Scratch work goes in /tmp or the scratch
  dir you are given; your only write in the repo is your own report file in results/audits/20261121_full_audit/.
- NEVER open, read, grep or summarise results/hand_coding/corpus_contexts_KEY_SEALED.csv: it is the sealed key
  for a blinded human coding task that has not happened yet. Do not report anything that reveals which split a
  blinded context came from.
- No GPU, no cloud, no network calls except none needed. Do not print credentials.
- src/scoring.py belongs to the owner: review it, do not change it.

OUTPUT: a markdown report. Each finding: ID, severity (critical / major / minor / note), area, the claim or code
affected (file:line or report/NOTES quote), evidence (numbers you recomputed, commands you ran), a concrete
failure scenario, and the smallest fix (code, analysis, wording, or an extra run with cost). Separate CONFIRMED
(you reproduced it) from SUSPECTED. End with a one-paragraph verdict on what the write-up can safely claim.
