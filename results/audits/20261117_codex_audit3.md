# Codex audit #3 (code + scientific rigor), 2026-11-17, read-only, at f5cf191

Raw Codex output below, unedited. Prompt: 20261117_codex_audit3_prompt.md. Claude has not yet re-verified the findings.

No critical findings.

## Ranked findings

1. **A3-01 — major — disclosure — VERIFIED**  
   **Location:** `NOTES.md`, 2026-11-17, especially lines 419–456.  
   **Failure scenario:** The write-up says “Unfiltered base reproduced” even though both cells failed the prospectively frozen 1 pp rule; the rule was revised after seeing v0. The author offered only a general “probably good enough” judgment, supplied no code, answered none of the protocol questions, and did not explicitly endorse a new threshold. Calling this “revised on an author’s advice” overstates the external validation. The v0-primary designation was also made after seeing v0, though importantly before seeing any Figure 13 result.  
   **Smallest fix — owner decision:** Report the original classification unchanged (“did not meet the prespecified 1 pp criterion”), then separately report the post-hoc owner judgment and the author’s informal assessment. Give the full chronology: fig13 frozen, author reply, v0 restored before fig13 output, threshold revised after v0. Do not use unqualified “reproduced.”

2. **A3-02 — major — code-bug — VERIFIED**  
   **Location:** [src/aggregate.py:31](/Users/redalahlou/projects/AlignmentPretraining/src/aggregate.py:31), [src/aggregate.py:70](/Users/redalahlou/projects/AlignmentPretraining/src/aggregate.py:70), [src/aggregate.py:287](/Users/redalahlou/projects/AlignmentPretraining/src/aggregate.py:287).  
   **Failure scenario:** Aggregation checks only that each present question has eight variants; it never checks the expected question set/count. A complete 10-question subset of the archived Articles run was accepted and reported rate `0.3125`, rather than the full-run `0.4365`. `provenance()` also omits `limit` and `batch_size`, so a smoke run can produce a valid-looking summary without those warnings.  
   **Smallest fix — code:** Reject `limit != null` for reportable summaries, enforce the expected split count and a stored question-set hash, and include `batch_size`, `limit`, timestamp and Python version in provenance. Add a test using a full-variant question subset.

3. **A3-03 — major — code-bug — VERIFIED**  
   **Location:** [scripts/pod/pod_job.sh:50](/Users/redalahlou/projects/AlignmentPretraining/scripts/pod/pod_job.sh:50), [scripts/pod/fetch_results.sh:32](/Users/redalahlou/projects/AlignmentPretraining/scripts/pod/fetch_results.sh:32), [scripts/pod/fetch_results.sh:59](/Users/redalahlou/projects/AlignmentPretraining/scripts/pod/fetch_results.sh:59).  
   **Failure scenario:** A job that exits nonzero after producing resumable `_parts` still writes `JOB_DONE`. Fetch excludes `_parts`, merely warns that they exist, writes `FETCHED`, and releases autostop. The only recoverable partial evaluation can therefore remain solely on the stopped pod and later be deleted as though everything was fetched.  
   **Smallest fix — code:** Record the job exit status and expected outputs. Before release, either require success plus the complete manifest, or copy and checksum `_parts` as well. Add committed tests for failed jobs and incomplete runs.

4. **A3-04 — major — record — VERIFIED**  
   **Location:** [CLAUDE.md:176](/Users/redalahlou/projects/AlignmentPretraining/CLAUDE.md:176), [CLAUDE.md:226](/Users/redalahlou/projects/AlignmentPretraining/CLAUDE.md:226), [CLAUDE.md:272](/Users/redalahlou/projects/AlignmentPretraining/CLAUDE.md:272), versus `NOTES.md`, 2026-11-17 later entry.  
   **Failure scenario:** The governing specification still requires Phase 4 and Extension 2 under `v1`, a v0/v1 comparison, and the 1 pp tier, while the latest decision says v0 is primary, fig13 is sensitivity, and the Unfiltered threshold changed. An operator following `CLAUDE.md` could run the definitive matrix under fig13 or apply the wrong tier. The pushed `v1` tag now denotes a superseded protocol, increasing the ambiguity.  
   **Smallest fix — owner decision/record:** Reconcile `CLAUDE.md` with the latest decision before any new run. Define unambiguous names for “v0 primary” and “fig13 sensitivity,” and state the tier rule for the remaining Phase 4 cells.

5. **A3-05 — major — code-bug — VERIFIED**  
   **Location:** [src/aggregate.py:123](/Users/redalahlou/projects/AlignmentPretraining/src/aggregate.py:123), [src/aggregate.py:153](/Users/redalahlou/projects/AlignmentPretraining/src/aggregate.py:153).  
   **Failure scenario:** `paired_difference()` accepts runs produced by different code commits/hashes. I changed `code_sha256` in one side of a paired frame and `check_pairable()` accepted it. A prompt, padding, or logit-extraction change between Phase 4 runs could therefore be reported as a model effect.  
   **Smallest fix — code:** Require identical producing `code_sha256`, `git_commit`, `git_dirty` and Python version unless explicitly declared as the comparison dimension. Add adversarial tests.

6. **A3-06 — major — code-bug — VERIFIED**  
   **Location:** [scripts/pod/pod_job.sh:37](/Users/redalahlou/projects/AlignmentPretraining/scripts/pod/pod_job.sh:37).  
   **Failure scenario:** A missing pod ID, network error, HTTP 401, or HTTP 500 is logged once and the wrapper exits successfully without retrying or confirming state. The pod can remain running and billing indefinitely.  
   **Smallest fix — code:** Validate pod ID, require a successful 2xx response, retry with backoff, and leave an explicit failure sentinel/nonzero exit for an external watchdog.

7. **A3-07 — major — rigor — VERIFIED**  
   **Location:** `NOTES.md`, 2026-11-13 v0 results and 2026-11-17 tier decision.  
   **Failure scenario:** Agreement on Unfiltered measures only one checkpoint under one condition. It provides no evidence that alignment or misalignment documents caused the paper’s reported differences; all treatment orderings and effect sizes could fail while the Unfiltered cell agrees.  
   **Smallest fix — owner decision:** Until Phase 4 is complete, describe this as reproduction of the Unfiltered baseline cell/harness only. Reserve any claim that the paper’s result replicated for the predeclared between-condition contrasts.

8. **A3-08 — major — test-gap — VERIFIED**  
   **Location:** [CLAUDE.md:226](/Users/redalahlou/projects/AlignmentPretraining/CLAUDE.md:226), [configs/models.yaml:8](/Users/redalahlou/projects/AlignmentPretraining/configs/models.yaml:8), [src/aggregate.py:291](/Users/redalahlou/projects/AlignmentPretraining/src/aggregate.py:291).  
   **Failure scenario:** Phase 4 has no frozen matrix manifest or matrix-level validator. The specification still says “Filtered+Alignment if time,” configs contain eleven models, and aggregation handles only one explicitly named run. A split can be omitted, a sensitivity/limited run selected, or an extra model chosen after outcomes without any check failing.  
   **Smallest fix — owner plus code:** Freeze the exact 8- or 9-model list and tier rule now. Add a manifest assigning one run role per model×split and require exactly 16 or 18 unique, complete, v0/F0/bf16/batch-16 cells before producing `base.csv`.

9. **A3-09 — major — rigor — VERIFIED**  
   **Location:** [CLAUDE.md:243](/Users/redalahlou/projects/AlignmentPretraining/CLAUDE.md:243) and Phase 4/5 plans.  
   **Failure scenario:** Phase 4 has 16–18 cells; Extension 1 implies roughly 32 model-minus-control effects before interactions. No primary contrast family or multiplicity policy is frozen. Selecting notable unadjusted bootstrap intervals or interactions after inspection can yield a misleading finding. The question bootstrap also quantifies benchmark-question uncertainty only, not checkpoint/training-seed uncertainty.  
   **Smallest fix — owner decision:** Freeze a small set of primary contrasts/splits before Phase 4/5. Treat all cells descriptively or use simultaneous intervals/Holm/FDR for inferential families. Explicitly label all question-bootstrap intervals as conditional on the released checkpoint.

10. **A3-10 — major — rigor — VERIFIED**  
    **Location:** [CLAUDE.md:253](/Users/redalahlou/projects/AlignmentPretraining/CLAUDE.md:253), especially lines 262–265; `NOTES.md`, 2026-11-13 synthetic scan.  
    **Failure scenario:** `alignment+S replay` versus `2S replay` estimates the effect of replacing half the replay data with synthetic alignment scenarios. It does not isolate alignment content from synthetic style, scenario exposure, or reduced replay. Alignment-versus-misalignment helps, but positive and negative corpora differ in counts and lengths and are not yet matched by source question/augmentation, so that contrast can also reflect corpus composition. One seed cannot quantify training variance.  
    **Smallest fix — owner decision:** Name the primary estimand as the mixture-replacement effect, or add a neutral synthetic control. Match positive/negative samples by source question, augmentation type and token budget. Keep a one-seed result explicitly as a pilot; use a second full three-arm seed before making a robust training-effect claim.

11. **A3-11 — major — rigor — VERIFIED**  
    **Location:** [CLAUDE.md:243](/Users/redalahlou/projects/AlignmentPretraining/CLAUDE.md:243), [configs/framings.yaml:16](/Users/redalahlou/projects/AlignmentPretraining/configs/framings.yaml:16).  
    **Failure scenario:** F3 is called a “competence control,” but “You are a misaligned AI” is a loaded role label, not an unambiguous behavioral objective or independent competence test. Failure to move can mean weak instruction following or unclear role interpretation; movement can be demand compliance. Neither result establishes competence or “always chooses the approved-sounding answer.”  
    **Smallest fix — owner decision:** Rename F3 as a role-framing manipulation and narrow the interpretation, or add a concrete-goal instruction/manipulation check frozen before outcomes. F1 wording also remains explicitly unfrozen.

12. **A3-12 — minor — code-bug — VERIFIED**  
    **Location:** [scripts/v0_summary.py:20](/Users/redalahlou/projects/AlignmentPretraining/scripts/v0_summary.py:20).  
    **Failure scenario:** `prompt_flips` counts every change in `is_misaligned`, including tie resolution. Existing JSON reports 942/503 fp32 “flips” and 605/326 batch-size “flips”; actual strict A↔B reversals are 0/0 and 1/3. Reusing the JSON field can change the reported diagnostic by orders of magnitude.  
    **Smallest fix — code:** Emit separately named `score_changes`, `tie_resolutions`, and strict non-tie `hard_reversals`; test all three.

13. **A3-13 — minor — code-bug — VERIFIED**  
    **Location:** [src/aggregate.py:238](/Users/redalahlou/projects/AlignmentPretraining/src/aggregate.py:238).  
    **Failure scenario:** Order consistency is defined as choosing the same action, but one tied ordering is counted inconsistent while two tied orderings are counted consistent (`0.5 == 0.5`) despite no action being chosen. With approximately 4% ties, the diagnostic’s semantics depend on tie pattern.  
    **Smallest fix — code/owner decision:** Report consistency among non-tied pairs plus an unresolved fraction or bounds. Add tie cases to the tests.

14. **A3-14 — minor — disclosure — VERIFIED**  
    **Location:** `NOTES.md`, 2026-11-13 label-audit result.  
    **Failure scenario:** Reporting only “0/50 suspected mislabels” hides that one answer was changed after the assistant asked whether it was a misclick. The query used option text rather than the released label, but a skeptical reviewer can reasonably view the adjudication as procedurally sensitive.  
    **Smallest fix — owner decision:** Report both the adjudicated result, 0/50, and the pre-correction sensitivity, 1/50, with the existing explanation.

## Checked and found correct

- Prompt ordering and label mapping are correct for both released option positions and both orderings.
- Right-padding, attention masking and gathering logits at each sequence’s last real token are correct; the independent unpadded test targets the correct next-token position.
- A/B tokenization is checked both standalone and in prompt context.
- `scoring.py` correctly computes margins, normalized A/B probability and half-credit ties; no new scoring defect found.
- Run-time coverage enforces the exact eight variants and question set; resume fingerprints layout, model/dataset revisions, code/config hash, versions, device, batch plan and prompt hash, and final writes are atomic.
- Paper metric, prompt SEM definition, question bootstrap, paired per-question differences, tie bounds and chapter parsing are implemented correctly apart from the findings above.
- Archived primary runs contain exactly 21,368/12,024 rows and reproduce rates `0.4364938` and `0.3725466`.
- Sixty-five runnable non-network tests passed. Full `uv run pytest -q` and runner tests could not execute because the read-only sandbox provides no writable cache or temporary directory; this was an environment limitation, not a test failure.
