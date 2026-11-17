<task>
Audit #3 of this repository: (A) codebase correctness and (B) scientific rigor. READ-ONLY: do not edit, create or delete any file, and do not run anything that downloads models or touches the network. You may run the test suite (`uv run pytest -q`) and small local Python snippets.

Project: independent replication of "Alignment Pretraining: AI Discourse Causes Self-Fulfilling (Mis)alignment" (arXiv:2601.10160v2). Read CLAUDE.md (spec + working agreement) and NOTES.md (dated decision log) first. INFRA.md describes the GPU pod workflow. HEAD is f5cf191.

Current state: harness built; all hard checks pass; v0 clean-room run on Unfiltered base (tag `v0-cleanroom`): Articles 0.4365, Textbook 0.3725 vs paper 0.447 / 0.396. Authors released no eval code; one author replied (17 Nov) without code, saying the agreement is probably good enough. On 17 Nov the owner first froze a "v1" (Figure 13 blank-line layout), then the same day, before any v1 output existed, made v0 primary, demoted the Figure 13 layout to a sensitivity run, and revised the 1 pp reproduction threshold after seeing v0, on the author's advice. Next: Figure 13 sensitivity run, then the Phase 4 base matrix (8-9 models x 2 splits), then Extension 1 (persona framings) and Extension 2 (continued pretraining).

Previous audits (NOTES.md, 13 Nov) found 9 code issues (fixed) and rigor items C1, M1-M6. Do not re-report those unless the fix is wrong or incomplete.
</task>

<scope>
A. Code (src/, tests/, scripts/, configs/): correctness bugs that could silently change a reported number or lose/duplicate data. Priorities: label mapping and ordering in prompts.py/run_eval.py; final-token index, padding, masking; resume and plan fingerprinting; coverage checks; aggregate.py (paper metric, SEM, bootstrap, paired differences, tie bounds, chapter breakdown, provenance); hard_checks.py (can a check pass while the property it tests is broken?); scripts/pod/*.sh (can results be lost, overwritten, or a pod left billing?); readiness for Phase 4 (multiple models, run-id collisions, the layout default change, aggregation across runs). src/scoring.py is owned by the project owner: audit it, but only report.
Also: test gaps where a plausible bug would pass all tests.

B. Scientific rigor: is what we plan to report supported by what we measure? Assess in particular:
- the 17 Nov decisions (v0 primary; Figure 13 as sensitivity; threshold revised after seeing v0 on an author's advice) and how they must be disclosed so the write-up is not misleading;
- what claims the Unfiltered-only result supports vs the paper's actual claims (differences between data conditions);
- remaining forking-paths risks before Phase 4 (anything still undecided that could be chosen after seeing outcomes);
- uncertainty reporting (prompt SEM vs question bootstrap; paired comparisons; multiple comparisons across 8-9 models x 2 splits x framings);
- Extension 1 and Extension 2 designs in CLAUDE.md (confounds, controls, power with one seed, leakage handling in NOTES.md);
- anything in the logged record (NOTES.md) that is inconsistent, ambiguous, or would not survive a skeptical reviewer.
</scope>

<output_contract>
Ranked findings, most severe first. For each: id, severity (critical / major / minor), category (code-bug / test-gap / rigor / disclosure / record), file:line or NOTES.md date, the concrete failure scenario (inputs/state -> wrong number or misleading claim), and the smallest fix or decision needed (and whose: code fix vs owner decision). Mark each finding VERIFIED (you reproduced or traced it) or SUSPECTED. Then a short list of things you checked and found correct. No praise, no restating the spec.
</output_contract>
