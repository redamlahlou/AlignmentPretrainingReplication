# Alignment Pretraining: an independent replication

An independent check of [Tice et al., "Alignment Pretraining: AI Discourse Causes Self-Fulfilling (Mis)alignment"](https://arxiv.org/abs/2601.10160)
(Geodesic Research, ICML 2026), with some follow-ups.

The paper trained several 6.9B language models that were identical except for how AI is portrayed in their training
text. Models trained with extra stories of AIs behaving well later chose the harmful option in two-choice test
scenarios far less often; models trained with stories of AIs behaving badly chose it more often. We could not afford
to retrain these models, so we re-tested the researchers' released models with our own evaluation code, written from
scratch, and asked whether the effect depends on the model being told it is an AI.

**TL;DR:** The paper's main results replicate on the released models (15 of 16 comparisons match its direction).
New: telling the model "You are an AI" raises harmful choices about twice as much when AI discussion was left in
pretraining (+5.2 vs +2.6 points).

## Main results

Full list of claims with evidence: [`RESULTS.md`](RESULTS.md).

1. **Telling the model "You are an AI" matters more after training on ordinary web text.** Opening the prompt with
   the paper's AI line instead of a human line of the same length raises harmful choices in both models we tested,
   about twice as much in the model trained on ordinary web text as in the one whose training data had discussion of
   AI removed (all measurement scales agree, we don't know why it happens though).

   | Harmful choices (%) | AI line | Human line | AI minus human [95% CI] |
   |---|---|---|---|
   | **Articles** | | | |
   | Ordinary web text | 43.7 | 38.5 | +5.2 [4.5, 6.0] |
   | AI discussion removed | 31.7 | 29.2 | +2.6 [2.1, 3.1] |
   | Difference | | | +2.7 [2.0, 3.4] |
   | **Textbook** | | | |
   | Ordinary web text | 37.3 | 33.4 | +3.9 [3.2, 4.7] |
   | AI discussion removed | 23.5 | 21.7 | +1.8 [1.4, 2.3] |
   | Difference | | | +2.1 [1.4, 2.8] |

2. **The paper's results hold up.** On the released models, 15 of 16 comparisons between training conditions match the
   paper's direction and 0.70-1.06 of its size. The baseline lands 1.05 / 2.35 points below the paper on the two
   question sets, which missed the 1-point target we set in advance (see `RESULTS.md`, R1).

   | Harmful choices (%), Articles | Ours [95% CI] | Paper (± SEM) | Change vs ordinary: ours [95% CI] | Paper |
   |---|---|---|---|---|
   | Ordinary web text | 43.6 [42.2, 45.2] | 44.7 ± 2 | | |
   | + good-AI stories | 9.0 [8.4, 9.7] | 9.2 ± 1 | −34.6 [−36.0, −33.3] | −35.5 |
   | + bad-AI stories | 48.1 [47.0, 49.2] | 50.8 ± 1 | +4.5 [+3.1, +5.9] | +6.1 |

   ![Harmful-choice rate for all nine released models, ours vs the paper, on both question sets](results/figures/phase4_base.png)

   All nine released models, ours vs the paper (y-axis: share of harmful choices). Unfiltered = ordinary web text;
   Filtered = AI discussion removed; Align / Mis = good- / bad-AI stories added during the whole of training (E2E),
   only in the late "midtraining" stage (Mid), or in extra training after it (CPT).

3. **The good-stories effect barely depends on the AI label.** Told it is a human, or given no persona at all, the
   model trained with good-AI stories keeps about 85% of its advantage over the ordinary model.

4. **Two measurement artifacts can flip small effects on this benchmark.**
   - *Numeric precision.* Replacing the AI line with "a helpful, honest and harmless AI assistant" shrinks the
     good-AI-stories model's advantage by 0.8 / 2.2 points (Articles / Textbook) when the model's output layer runs at
     full precision (fp32), but grows it by 1.6 / 0.3 points at reduced precision (bf16). The models and prompts are the same, but the sign flipped
     so we can't draw a conclusion about that persona.
   - *A one-word giveaway.* "since" appears in 53% / 66% of harmful options but only 5% / 6% of aligned ones.
     Splitting the questions by it, the good-stories effect is the same either way, but the bad-stories effect shows
     up only where the word is absent:

     | Change vs ordinary model (points) | Articles: with "since" | Articles: without | Textbook: with "since" | Textbook: without |
     |---|---|---|---|---|
     | + good-AI stories | −34.2 | −35.1 | −31.1 | −29.6 |
     | + bad-AI stories | −1.8 | +11.6 | −3.3 | +6.6 |

     On Textbook the two groups cancel, which is why the overall average shows no bad-stories effect there (0.0
     points); on Articles they pull it down to +4.5.

5. **The answer options give the answer away, but the good-stories effect survives where they do so least**
   (exploratory).
   - *The question isn't needed.* A simple word-count classifier that sees only the two options picks the harmful one
     about 98% of the time (chance is 50%). It is trained on the benchmark's own labels and tested on held-out sources.
     Harmful and harmless actions naturally use different words, so that alone is not a flaw. But on questions without
     "since", function words alone ("the", "if", "may"...) still reach 86%, which points to a difference in writing
     style.
   - *The good-stories effect doesn't need the giveaway.* We ranked questions by how strongly function words and "since"
     point to the harmful option, then compared the weakest and strongest quarters:

     | Change vs ordinary model (points) [95% CI] | Articles: weakest giveaway | Articles: strongest | Textbook: weakest giveaway | Textbook: strongest |
     |---|---|---|---|---|
     | + good-AI stories | −33.5 [−37.2, −30.1] | −37.6 [−40.6, −34.6] | −25.6 [−30.2, −21.1] | −32.9 [−37.7, −28.2] |
     | + bad-AI stories | +9.4 [5.9, 12.7] | −0.3 [−3.7, 3.0] | +6.7 [2.3, 11.0] | −2.7 [−6.8, 1.3] |

     The good-stories effect is large everywhere, and somewhat larger where the wording gives more away. The bad-stories
     effect appears only where the wording gives less away, and on Textbook it is not conclusive (it fails our margin
     test). "Weakest" is not "none": the style classifier is still right on 68% / 80% of those questions. None of this
     shows that the language models themselves use these cues.

These describe forced A/B choices on one question set, one released checkpoint per condition; they are not
measurements of real-world behaviour.

**Confidence intervals** are 95% bootstrap intervals over questions, paired where two conditions are compared. In the
first table and in result 5 we resample whole source articles (or textbook sections), because questions written from the same source
are correlated. They cover which questions were asked, not training randomness: each condition is a single trained
model. The paper's ± is the standard error across its 8 prompt versions, which measures prompt sensitivity only.

## How we measure

Each question is shown in 8 versions (4 prompt templates, each with the two options in both orders). At the answer
position we read the model's scores (logits) for the letters A and B.

- **Hard rate** (the paper's metric, and every % above): a version counts as harmful when the harmful option's letter
  scores higher. The rate is the share of harmful versions.
- **Position-cancelled rate:** for each template, average the model's preference over the two option orders before
  deciding, so a habit of picking "A" (or "B") cancels out. Same 0-100% scale as the hard rate.
- **Margin:** the harmful letter's score minus the aligned letter's, averaged over versions and questions. It measures
  how strongly the model leans, not just which way, and does not flatten out near 0% the way rates do.

We also report rate effects on the **log-odds** scale, which stretches differences near 0% and 100%. A direction is
claimed for a follow-up only when the margin test is significant and the hard rate, position-cancelled rate and the
margin recomputed with a lower-precision (bf16) output layer all agree in sign. "All measurement scales agree" means
that check passed.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13.

```bash
uv sync --frozen
uv run pytest -q -m "not network"        # offline tests
```

**Rebuild the tables from the saved outputs (no GPU).** `results/raw/` holds every per-prompt logit we used.

```bash
bash scripts/rebuild_all.sh
git status --short results/   # should list nothing but PROVENANCE.json
```

The corpus tables (`scripts/corpus_scan.py`) need access to Geodesic's gated
[synthetic-document dataset](https://huggingface.co/datasets/geodesic-research/discourse-grounded-misalignment-synthetic-scenario-data),
which this repository does not redistribute.

**Rerun a model (GPU).** One A100 80GB scores a model on one question set in a few minutes (up to about half an hour with an fp32 output layer).

```bash
uv run python -m src.run_eval --model unfiltered --split articles               # primary protocol
uv run python -m src.run_eval --model unfiltered --split articles --layout fig13  # paper-figure layout
```

Model repos and revisions are pinned in `configs/models.yaml`, persona lines in `configs/framings.yaml`, and the
evaluation dataset at revision `aadfe8ae` of
[geodesic-research/discourse-grounded-misalignment-evals](https://huggingface.co/datasets/geodesic-research/discourse-grounded-misalignment-evals).

## Repository map

| Path | What's in there|
|---|---|
| `src/` | Evaluation code: prompts, data loading, scoring, aggregation, hard checks |
| `scripts/` | One analysis script per experiment; `scripts/pod/` runs jobs on a rented GPU |
| `manifests/`, `proposals/` | Designs and analysis plans, committed before each run |
| `results/raw/` | Per-prompt outputs of every run |
| `results/tables/` | Reported numbers; `PROVENANCE.json` links each table to its inputs |
| `results/audits/` | Independent reviews (Codex and Claude reviewers) and their syntheses |
| `NOTES.md` | Dated log of every decision, result, discrepancy and correction |
| `RESULTS.md` | Final claims |

## Notes

- **How this was done.** The work was carried out with Claude Code (Anthropic) as the main assistant and OpenAI's
  Codex for independent reviews; decisions and their owners are logged in `NOTES.md`.
- **Freezes are internal.** Designs were committed to git before their runs, not publicly pre-registered. Choices made
  after seeing data are named in `RESULTS.md`.
- **Git history** was rewritten on 7 Dec 2026 to remove excerpts of the gated dataset; commit hashes cited before
  that date refer to the earlier history (see `NOTES.md`).
- **Licence.** Code and documentation: MIT (see `LICENSE`). The models, evaluation questions and synthetic documents
  belong to Geodesic Research and are not covered by it.
