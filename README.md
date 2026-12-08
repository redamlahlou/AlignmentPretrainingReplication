# Alignment Pretraining: an independent replication

An independent check of [Tice et al., "Alignment Pretraining: AI Discourse Causes Self-Fulfilling (Mis)alignment"](https://arxiv.org/abs/2601.10160)
(Geodesic Research, ICML 2026), with one extension.

The paper trained several 6.9B language models that were identical except for how AI is portrayed in their training
text. Models trained with extra stories of AIs behaving well later chose the harmful option in two-choice test
scenarios far less often; models trained with stories of AIs behaving badly chose it more often. We could not afford
to retrain these models, so we re-tested the researchers' released models with our own evaluation code, written from
scratch, and asked whether the effect depends on the model being told it is an AI.

Write-up: *link to be added*.

## Main results

Full list of claims, with evidence and status: [`RESULTS.md`](RESULTS.md).

1. **Telling the model "You are an AI" matters more after training on ordinary web text.** Opening the prompt with
   the paper's AI line instead of a human line of the same length raises harmful choices in both models we tested,
   about twice as much in the model trained on ordinary web text as in the one whose training data had discussion of
   AI removed (exploratory; all measurement scales agree; mechanism not identified).

   | Harmful choices (%) | Articles: AI line | Articles: human line | Textbook: AI line | Textbook: human line |
   |---|---|---|---|---|
   | Ordinary web text | 43.7 | 38.5 | 37.3 | 33.4 |
   | AI discussion removed | 31.7 | 29.2 | 23.5 | 21.7 |

2. **The paper's results hold up.** On the released models, 15 of 16 comparisons between training conditions match the
   paper's direction and 0.70-1.06 of its size. The baseline lands 1.05 / 2.35 points below the paper on the two
   question sets, which missed the 1-point target we set in advance (see `RESULTS.md`, R1).

   | Harmful choices (%), Articles | Ours | Paper |
   |---|---|---|
   | Ordinary web text | 43.6 | 44.7 |
   | + good-AI stories | 9.0 | 9.2 |
   | + bad-AI stories | 48.1 | 50.8 |

3. **The good-stories effect barely depends on the AI label.** Told it is a human, or given no persona at all, the
   model trained with good-AI stories keeps about 85% of its advantage over the ordinary model.

4. **Small effects on this benchmark are fragile.** Shifts of a few points can change sign with the numeric precision
   of the model's output layer (which is why we make no claim about the "helpful, honest and harmless" persona).
   The benchmark also has a lexical giveaway: "since" marks most harmful options. The main effect does not depend on
   it, but the bad-AI-stories effect is hidden by it in the average.

These describe forced A/B choices on one question set, one released checkpoint per condition; they are not
measurements of real-world behaviour. A controlled continued-pretraining experiment is designed but deferred
(budget).

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13.

```bash
uv sync --frozen
uv run pytest -q -m "not network"        # offline tests
```

**Rebuild the tables from the saved outputs (no GPU).** `results/raw/` holds every per-prompt logit we used.

```bash
uv run python -m src.matrix manifests/phase4_base.yaml --out results/tables/base.csv
uv run --with matplotlib==3.9.2 python scripts/phase4_analysis.py
uv run python scripts/e2e_fp32_analysis.py
uv run python scripts/sensitivity_analysis.py
uv run python scripts/phase5_analysis.py
uv run python scripts/c_neutral_prefix.py
uv run python scripts/q1q2_analysis.py
uv run python scripts/followup2_analysis.py
uv run python scripts/followup3_analysis.py
uv run python scripts/margin_check.py analyse
uv run python scripts/margin_check.py --manifest margin_check_h analyse
uv run python scripts/table_provenance.py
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

| Path | What it holds |
|---|---|
| `src/` | Evaluation code: prompts, data loading, scoring, aggregation, hard checks |
| `scripts/` | One analysis script per experiment; `scripts/pod/` runs jobs on a rented GPU |
| `manifests/`, `proposals/` | Designs and analysis plans, committed before each run |
| `results/raw/` | Per-prompt outputs of every run |
| `results/tables/` | Every reported number; `PROVENANCE.json` links each table to its inputs |
| `results/audits/` | Independent reviews (Codex and Claude reviewers) and their syntheses |
| `NOTES.md` | Dated log of every decision, result, discrepancy and correction |
| `RESULTS.md` | The claims that stand |

## Notes

- **How this was done.** The work was carried out with Claude Code (Anthropic) as the main assistant and OpenAI's
  Codex for independent reviews; decisions and their owners are logged in `NOTES.md`. The scoring code
  (`src/scoring.py`) was written by the author.
- **Freezes are internal.** Designs were committed to git before their runs, not publicly pre-registered. Choices made
  after seeing data are named in `RESULTS.md`.
- **Git history** was rewritten on 7 Dec 2026 to remove excerpts of the gated dataset; commit hashes cited before
  that date refer to the earlier history (see `NOTES.md`).
- **Licence.** Code and documentation: MIT (see `LICENSE`). The models, evaluation questions and synthetic documents
  belong to Geodesic Research and are not covered by it.
