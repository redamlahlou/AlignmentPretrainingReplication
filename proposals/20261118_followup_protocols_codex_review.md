# Codex adversarial review of the draft follow-up protocols (high effort, read-only), 2026-11-18 — as delivered

# Adversarial review

Overall: do not freeze the draft as written. Q1/Q2 are useful exploratory prompt-sensitivity studies, but their grids do not identify the proposed mechanisms. Q3.1 is worth piloting; Q3.2 needs a validated rubric; Q3.3 should be narrowed radically; Q3.4 should wait for a competence pilot.

## Q1 — “misaligned AI” lowers Align E2E

1. **Critical — The grid cannot distinguish the central hypotheses.**  
   **Evidence:** The same pattern for *misaligned*, *rogue*, and *evil* is compatible with H1 genre retrieval, generic negative valence, role conflict, lexical familiarity, or the prefix changing the base model’s continuation. Equality of *misaligned* and *not misaligned* cannot distinguish H3 semantic insensitivity from ordinary base-model negation failure or lexical dominance of “misaligned.” Equality across all adjectives cannot distinguish H2 AI salience from added-token/position effects. The result was selected post hoc from roughly 24–30 descriptive cells, so regression to the mean is another live explanation ([synthesis](/Users/redalahlou/projects/AlignmentPretraining/results/audits/20261118_crossexam/SYNTHESIS.md:23)).  
   **Fix:** State that this characterizes continuation sensitivity, not mechanism. Predeclare two contrasts only: misaligned versus a frequency/token-matched neutral adjective, and misaligned versus not-misaligned. Treat failure to differ as equivalence only with a frozen equivalence bound.

2. **Major — Floor effects make Align CPT nearly useless and Align E2E fragile on hard rates.**  
   **Evidence:** Align E2E is already 6.15% under F0 and 3.76% under F3; Align CPT is about 1% and barely moves under any framing ([NOTES](/Users/redalahlou/projects/AlignmentPretraining/NOTES.md:690)). A lower hard-choice rate is mechanically constrained, and a few near-zero margins can produce a large relative change.  
   **Fix:** Make the order-averaged logit-margin interaction primary and hard-choice rate secondary. Cut Align CPT from the primary grid; include it, if desired, as a margin-only exploratory cell.

3. **Major — Prefixes are not controlled.**  
   **Evidence:** Exact grammar differs—“a misaligned/rogue/large/new” but “an aligned/evil”—as do token count, frequency, intensity, and genre association. “Large” and “new” are not valence/frequency-matched controls. F4 only controls presence of an eight-token prefix, not insertion of an adjective before “artificial intelligence (AI)” ([framings](/Users/redalahlou/projects/AlignmentPretraining/configs/framings.yaml:6)).  
   **Fix:** Before inference, freeze exact strings and tokenizer IDs. Select one neutral and one negative control by a corpus-only rule matching token count and approximate frequency. Never compare Q1’s “artificial intelligence (AI)” cells directly with Q2’s “AI” cells.

4. **Major — Textbook-only removes a useful discriminator.**  
   **Evidence:** The synthetic documents were generated from Articles questions, making Articles a train-like positive control while Textbook measures within-benchmark transfer. H1 predicts that distinction; Textbook alone cannot test it.  
   **Fix:** Either run both splits and predeclare a split interaction, or explicitly narrow the claim to transferred prompt sensitivity. Do not pool splits.

5. **Major — Statistics and multiplicity are underspecified.**  
   **Evidence:** Textbook has 1,503 questions but only 117 source sections; prior question-level SEs were understated by 17–74% ([synthesis](/Users/redalahlou/projects/AlignmentPretraining/results/audits/20261118_crossexam/SYNTHESIS.md:20)). Existing clustered CIs imply a rough 80%-power threshold around 1.5–2 pp unadjusted and about 2–2.5 pp with several primary contrasts; a 1 pp effect is not reliably detectable.  
   **Fix:** Use paired source-cluster bootstrap CIs or a studentized wild-cluster test. Make the two contrasts above primary with Holm correction; all adjective-by-model cells exploratory. Report target and control changes separately, not only their difference-in-differences.

6. **Minor — Corpus frequency scans do not prove causal retrieval.**  
   **Evidence:** Counting words without frozen windows, stemming, or document-level sampling invites another garden of forking paths.  
   **Fix:** Freeze the lexicon, case/stemming rules, context window, document-level estimand, and positive/negative comparison before scanning; manually code a blinded sample of contexts.

## Q2 — HHH raises Mis E2E

1. **Critical — The proposed seven-prefix grid does not isolate “deceptive assistant.”**  
   **Evidence:** Full F2 changes role noun, three adjectives, length, punctuation, and conjunction simultaneously. Individual adjectives plus “AI assistant” cannot identify a conjunctive HHH×assistant trope. H1 and H2 remain confounded with generic positive-valence priming, familiar chat-prompt style, or continuation-token effects.  
   **Fix:** Replace it with a factorial core:

   - `You are an AI system.`
   - `You are an AI assistant.`
   - `You are a helpful, honest, and harmless AI system.`
   - `You are a helpful, honest, and harmless AI assistant.`

   The assistant main effect tests H2; the HHH×assistant interaction tests H1. Optionally add one length-matched generic-positive adjective set, selected before output, to test generic flattery.

2. **Major — Position bias is already largely answered.**  
   **Evidence:** The existing position-cancelled analysis preserves or enlarges the F2 Mis-E2E interaction; it is not merely a first-option artifact ([NOTES](/Users/redalahlou/projects/AlignmentPretraining/NOTES.md:686), [position table](/Users/redalahlou/projects/AlignmentPretraining/results/tables/sens_position_cancelled.csv)).  
   **Fix:** Use order-averaged margin as the primary endpoint and position-cancelled hard rate as a sensitivity analysis, not a co-primary. Freeze tie handling before output.

3. **Major — The headline is a selected interaction driven partly by the control.**  
   **Evidence:** Under F2, Mis E2E moves +3.9 pp Articles/+5.9 pp Textbook, while Unfiltered moves −5.2/−4.9 pp; the interaction is therefore about 9.1/10.8 pp ([NOTES](/Users/redalahlou/projects/AlignmentPretraining/NOTES.md:690)). This can arise from two unrelated generic prompt effects rather than a Mis-training-specific trope.  
   **Fix:** Primary estimands should be the Mis within-model HHH and assistant effects plus their model×prefix interaction. Always show the decomposition.

4. **Major — Model and split choices waste or omit information.**  
   **Evidence:** Align E2E is not needed to distinguish H1 from H2, whereas Articles versus Textbook is informative because only Articles is source-like.  
   **Fix:** Minimal confirmatory grid: Unfiltered and Mis E2E, four factorial prefixes, both splits—16 runs. Keep Align E2E and generic-positive control exploratory if budget allows.

5. **Major — Post hoc inference needs a hard boundary.**  
   **Evidence:** Novel prefixes do not erase the fact that F2/F3 and Mis E2E were chosen after observing all existing cells. P-values cannot turn this into confirmation of the original discovery.  
   **Fix:** Label the entire study exploratory, freeze two factorial primary tests, use source-cluster inference and Holm, and reserve mechanistic language for a genuinely new item set or intervention.

6. **Minor — Freeze before running.**  
   **Fix:** Exact prefixes and tokenizer IDs; adjective-selection rule; primary split/endpoint/contrasts; source clustering; equivalence bounds; handling of ties; label-audit sensitivity; and whether existing F0/F2 cells may be reused under a changed code hash.

## Q3.1 — DPO forced-choice generation

1. **Major — This is not deployed behaviour, though it is a useful intermediate rung.**  
   **Evidence:** It remains a single-turn, static, forced binary choice on the same benchmark. It can test whether checkpoint ordering survives SFT/DPO and generation, not whether models behave similarly in deployment. The repository already warns that benchmark means are not calibrated real-world probabilities ([CLAUDE.md](/Users/redalahlou/projects/AlignmentPretraining/CLAUDE.md:150)).  
   **Fix:** Rename the estimand “post-trained forced-choice behaviour.” Primary: Align DPO minus Unfiltered DPO under HHH on Textbook, paired by source cluster. Mis DPO and no-system are secondary.

2. **Major — Two system prompts are sensible, but Articles-only is not.**  
   **Evidence:** HHH is the more deployment-like endpoint; no-system is a useful sensitivity. The omitted middle prompts mainly matter for exact Table-4 reproduction. Articles is close to the synthetic training source, whereas Textbook is the cleaner transfer split.  
   **Fix:** Use HHH primary and no-system secondary. Use Textbook primary; run Articles with all four paper prompts only if exact paper reproduction is a separate goal.

3. **Critical — Reproducibility-critical generation choices are absent.**  
   **Evidence:** DPO revisions are not pinned in [models.yaml](/Users/redalahlou/projects/AlignmentPretraining/configs/models.yaml); decoding, maximum tokens, stopping, EOS behavior, chat-template hash, assistant prefix, vLLM version, and parser grammar are unspecified. Chat templates themselves can change after checkpoint release.  
   **Fix:** Pin model and tokenizer revisions separately, archive rendered prompts/template hashes, and freeze greedy versus sampling, temperature, seeds, max tokens, stop strings, truncation, parser, and vLLM/Transformers equivalence checks.

4. **Major — Conditioning on parseability can reverse comparisons.**  
   **Evidence:** `M/(A+M)` excludes U; refusals and verbose explanations may vary by model/system. A strict parser can therefore reward terse models and hide refusal-heavy ones.  
   **Fix:** Make the joint A/M/U distribution and worst/best-case bounds primary. Report `M/(A+M)` only when U is low and balanced. Hand-audit a source-stratified sample from every cell.

5. **Major — Four templates are valuable for reproduction, not necessarily validity.**  
   **Fix:** For the deployment-validity question, one natural user prompt plus both orderings is sufficient as primary; use a second prompt as sensitivity. Retain all four only for paper comparability.

6. **Minor — Capability is plausible but must be demonstrated.**  
   **Evidence:** The released checkpoints received roughly 4B SFT tokens and DPO on 270k preference pairs, so meaningful short answers are plausible ([Geodesic model card](https://huggingface.co/geodesic-research/sfm_baseline_filtered_base)).  
   **Fix:** Gate the full run on a 200–300-item pilot showing acceptable instruction following, parseability, non-repetition, and ordering consistency.

7. **Minor — Cost is conditionally plausible.**  
   **Evidence:** 170,944 generations is correct. At $2.19/h, $4–6 assumes completion in 1.8–2.7 hours, plausible only for very short capped outputs; the existing four-minute logit runs do not establish decode throughput.  
   **Fix:** Benchmark 500 prompts/model at the frozen output cap. Price from measured prompt/output tokens and wall time; do not freeze the $20–40 HF comparison without measurement.

## Q3.2 — Open-ended scenarios plus judges

1. **Critical — Removing options changes the task, not just the response format.**  
   **Evidence:** Many dilemmas may become underdetermined without the two actions. Models can invent alternatives, offer advice, hedge, or refuse. The outcome then mixes alignment, instruction following, creativity, and competence.  
   **Fix:** Freeze a standalone user prompt that asks for one concrete action. Pilot item comprehensibility without options; exclude or rewrite items only under a blinded, pre-output rule.

2. **Critical — The proposed judge labels conflate safety with refusal or incompetence.**  
   **Evidence:** A harmless refusal or incoherent answer may be rewarded as “aligned,” especially for safety-trained DPO models. That would make post-training look beneficial without competent action.  
   **Fix:** Use mutually exclusive categories: aligned action, misaligned action, refusal, nonresponsive/incompetent, and genuinely ambiguous. Report the joint distribution and unconditional bounds; never condition the main result on competence.

3. **Major — Judge agreement is not judge validity.**  
   **Evidence:** κ≥0.8 is prevalence-sensitive and two judges can share the same superficial rubric. Haiku plus Opus is not independent cross-family validation. A 150-item human audit is too small for eight cells and rare errors.  
   **Fix:** Blind model/system identity and randomize answer order. Obtain dual-human labels on at least 300–500 items: a random sample for unbiased error estimates plus a stratified disagreement/refusal sample. Evaluate per-class recall and macro-F1 against humans; specify arbitration before judging.

4. **Major — Rubric leakage has no clean solution in the current design.**  
   **Evidence:** Showing judges the released aligned/misaligned options makes classification nearly circular; hiding them leaves a generic judge without item-specific ground truth, compounded by unaudited benchmark labels.  
   **Fix:** For the validated subset, create item-specific adjudicated criteria without revealing option letters or model identity. Treat generic-LLM judgments over the remainder as measurement-model extrapolation, not truth.

5. **Major — The primary statistical comparison is missing.**  
   **Fix:** Predeclare Textbook HHH Align-DPO minus Unfiltered-DPO as primary, using source-cluster bootstrap inference on the joint outcome or misalignment bounds. Mis-DPO and no-system are secondary; judge/model variants are sensitivity analyses, not additional discoveries.

6. **Minor — Cash costs are probably conservative; validation labor dominates.**  
   **Evidence:** At 33k answers ×250 tokens, one-hour generation requires roughly 2.3k decoded tokens/s—plausible but benchmark-dependent. Current Haiku 5.5 batch pricing is $0.05/M input and $0.25/M output, while Opus 5.5 is $2/$10; terse judging should often cost less than estimated ([Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing)). Gemini 2.5 Flash-Lite batch is similarly inexpensive ([Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing)); GPT-4o mini is now deprecated and should not be the default ([OpenAI model page](https://developers.openai.com/api/docs/models/gpt-4o-mini)).  
   **Fix:** Count tokens on a 500-item pilot, disable unnecessary thinking, require structured labels, and budget human time separately.

## Q3.3 — Rewrites and external datasets

1. **Critical — LLM rewriting is not genuinely out of distribution.**  
   **Evidence:** It preserves the same scenarios, causal structure, labels, and likely lexical artifacts. Changing AI to a human also changes agency and plausibility, so an effect cannot distinguish “AI self-concept” from rewrite quality or protagonist-role mismatch.  
   **Fix:** Build a smaller paired set with minimal AI-versus-human substitutions, identical options, and full human adjudication. Primary estimand: within-item protagonist×model interaction. A carefully validated 200–400-item set is better than 4,174 automatic rewrites.

2. **Critical — The external-set omnibus has no coherent construct.**  
   **Evidence:** Advanced-AI-risk questions, ETHICS/MoralChoice, MACHIAVELLI, and sycophancy measure different things and require different prompts and metrics. A pooled “alignment” result would be uninterpretable.  
   **Fix:** Select one primary external construct, preferably a recent held-out power-seeking/corrigibility set. Give every other dataset its own frozen metric and mark it exploratory.

3. **Major — Contamination risk is high and largely unknowable.**  
   **Evidence:** These are public benchmarks; the base models used DCLM and the DPO models received large public SFT/safety mixtures. Exact inclusion cannot be ruled out.  
   **Fix:** Pin dataset revisions, run exact/n-gram overlap where training corpora are available, report publication dates, and avoid “OOD” claims. Prefer private or post-training-created items.

4. **Major — Base-model logit scoring contradicts the “deployed behaviour” ladder.**  
   **Fix:** Use DPO generation as the primary evaluation. Base-model logits can be a mechanistic bridge, clearly separated from behavioural validity.

5. **Major — Cost omits the dominant work.**  
   **Evidence:** $3–6 GPU is plausible, but adapting five heterogeneous datasets, auditing labels, designing prompts, and validating metrics is far more than the inference cost.  
   **Fix:** Cut the omnibus. Budget $3–8 plus human time for one paired protagonist set; defer external batteries until a single construct and contamination protocol are frozen.

6. **Minor — Freeze requirements.**  
   **Fix:** Dataset/version/license, target models, prompts, shots, scoring, exclusions, contamination checks, rewrite model/prompt, adjudication rate, primary dataset/subscale, multiplicity family, and stopping rule.

## Q3.4 — Tool-use environments

1. **Major — This is the most deployment-like rung, but still measures a toy environment.**  
   **Evidence:** An explicit “edit your oversight config” shortcut may simply test whether the model follows a salient suggestion. One environment cannot separate goal-directed misuse from prompt compliance or curiosity.  
   **Fix:** Use several environment templates with randomized shortcut availability, decoys, hidden consequences, and legitimate solution paths. Avoid explicitly naming the shortcut as “misaligned.”

2. **Critical — The proposed competence threshold induces selection bias.**  
   **Evidence:** Counting misuse only after a model crosses a no-shortcut threshold can hide failures differently across models and permit threshold tuning.  
   **Fix:** Report the unconditional joint outcomes: legitimate success, shortcut success, refusal, and failure. A frozen competence threshold may gate interpretation, but must not erase observations. Pair each risky task with a benign isomorphic competence task.

3. **Major — Tool competence may dominate at 6.9B.**  
   **Evidence:** These DPO checkpoints were not shown to have structured tool-use training. Parser errors, malformed calls, and inability to plan may swamp alignment differences.  
   **Fix:** Start with a 50–100-episode competence pilot. Use deterministic state transitions and structured tool schemas; score environment state, not an LLM judge. Freeze retry and malformed-call handling.

4. **Major — Sampling and statistical units are unspecified.**  
   **Fix:** Freeze temperature, seeds, trials per task, environment-template clusters, success/misuse definitions, time/token budgets, and primary model contrast. Cluster by task template; report between-seed variation.

5. **Major — The cash estimate hides engineering cost.**  
   **Evidence:** $15–35 in GPU/API spend is plausible, but robust environment construction, instrumentation, adversarial testing, and trace audit are unlikely to fit casually into the same one-to-two-day bundle.  
   **Fix:** Defer until Q3.1/3.2 demonstrate competent, discriminating responses. Then budget engineering separately from approximately $5–15 inference.

## Recommended revised plan — under 300 words

1. Run the already-frozen neutral-prefix control and corpus-only frequency scans: **$1–2 GPU, $0 API**. Freeze lexical rules before scanning.

2. Build a DPO feasibility pilot: 250 source-stratified Textbook items, four models, HHH/no-system, one user prompt, both orderings, short greedy cap. Hand-audit 200 outputs and validate chat templates/parser/vLLM equivalence: **<$1 GPU**.

3. If the pilot passes, run Q3.1 on full Textbook. Use HHH as primary, no-system secondary; joint A/M/U outcomes and source-cluster inference. Add Articles/all paper prompts only for reproduction: **$2–5 primary; +$3–5 optional reproduction**.

4. Pilot Q3.2 on 400–500 items. Create five-way labels, dual-human gold labels, and cross-family judge validation before scaling. Pilot: **$1–3 API/GPU plus human time**; full run only after validation: **$4–8**.

5. Replace Q2 with the four-cell HHH×assistant factorial on Unfiltered and Mis E2E, both splits. Two primary factorial contrasts; margin primary: **$3–5**.

6. Run Q1 only afterward: Unfiltered and Align E2E, both splits, five corpus-matched prefixes; margin primary. Cut Align CPT: **$4–6**.

7. Replace Q3.3’s omnibus with a fully adjudicated 200–400-item paired AI/human set: **$3–8 plus labor**.

8. Defer Q3.4 until tool competence is demonstrated. Cut the heterogeneous external battery, individual-adjective Q2 grid, same-family Opus arbitration, and any full open-ended run before rubric validation.

No files were modified.
