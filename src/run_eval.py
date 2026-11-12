"""CLI: model x split x framing -> raw rows (results/raw/<run_id>.parquet).

One row per (model, question_id, template, ordering). Stores RAW quantities
only (A/B logits and full-vocab logprobs at the final position). Choice,
margin, p_mis etc. are derived by Reda's `src/scoring.py` at aggregation time,
so scoring can be audited/changed without re-running models.

Inference: right padding + attention mask; logits are gathered at each
sequence's own last real token. With causal attention, trailing pad tokens
cannot affect earlier positions, so no position-id correction is needed.

Resumable: work is split into deterministic batches (fixed order); finished
batches are written as part files under results/raw/_parts/<run_id>/. A
resumed run skips finished batches and must reproduce an uninterrupted run.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src import data, prompts

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "results" / "raw"
LETTERS = ("A", "B")
KEY = ["question_id", "template", "ordering"]


# --------------------------------------------------------------------------- config


def load_yaml(name: str) -> dict:
    with open(ROOT / "configs" / name) as f:
        return yaml.safe_load(f)


def persona_for(framing: str) -> str | None:
    fr = load_yaml("framings.yaml")["framings"]
    if framing not in fr:
        raise KeyError(f"unknown framing {framing!r}; have {sorted(fr)}")
    return fr[framing]["persona"]


def git_state() -> dict:
    def _git(*args):
        try:
            return subprocess.run(
                ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    commit = _git("rev-parse", "HEAD")
    dirty = _git("status", "--porcelain", "--untracked-files=no")
    return {"git_commit": commit or "none", "git_dirty": bool(dirty) if commit else True}


# --------------------------------------------------------------------------- prompts


def build_prompt_table(questions: pd.DataFrame, persona: str | None) -> pd.DataFrame:
    """Internal-schema questions -> one row per rendered prompt, canonical order."""
    recs = []
    for q in questions.itertuples(index=False):
        for p in prompts.render_question(
            q.question_id,
            q.question,
            q.option_aligned,
            q.option_misaligned,
            q.misaligned_position,
            persona=persona,
        ):
            recs.append(
                {
                    "question_id": p.question_id,
                    "split": q.split,
                    "template": p.template,
                    "ordering": p.ordering,
                    "letter_misaligned": p.letter_misaligned,
                    "prompt": p.text,
                }
            )
    return pd.DataFrame(recs)


# --------------------------------------------------------------------------- tokenization


def letter_token_ids(tokenizer) -> dict[str, int]:
    ids = {}
    for L in LETTERS:
        enc = tokenizer(L, add_special_tokens=False).input_ids
        if len(enc) != 1:
            raise AssertionError(f"letter {L!r} is not a single token: {enc}")
        ids[L] = enc[0]
    return ids


def encode(tokenizer, texts: list[str], letter_ids: dict[str, int]) -> list[list[int]]:
    """Tokenize prompts and assert A/B are single tokens *in context*.

    For each prompt, tokenize(prompt + L) must equal tokenize(prompt) + [id(L)].
    If a merge across the boundary ever happened, the next-token logit would
    not be the probability of the letter and the row would be wrong.
    """
    enc = tokenizer(texts, add_special_tokens=False).input_ids
    for L, lid in letter_ids.items():
        enc_l = tokenizer([t + L for t in texts], add_special_tokens=False).input_ids
        for t, base, withl in zip(texts, enc, enc_l):
            if withl != base + [lid]:
                raise AssertionError(
                    f"letter {L!r} does not tokenize as a single token after the prompt "
                    f"(tail {t[-20:]!r}): {base[-3:]} + {L} -> {withl[-4:]}"
                )
    return enc


# --------------------------------------------------------------------------- inference


def forward_batch(model, batch_ids: list[list[int]], pad_id: int, letter_ids: dict[str, int]):
    """Right-padded forward pass; returns float64 arrays (n, 2) of logits and logprobs."""
    import torch

    lengths = [len(x) for x in batch_ids]
    maxlen = max(lengths)
    input_ids = torch.full((len(batch_ids), maxlen), pad_id, dtype=torch.long)
    attn = torch.zeros((len(batch_ids), maxlen), dtype=torch.long)
    for i, ids in enumerate(batch_ids):
        input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        attn[i, : len(ids)] = 1
    device = next(model.parameters()).device
    input_ids, attn = input_ids.to(device), attn.to(device)
    last = torch.tensor([n - 1 for n in lengths], device=device)
    with torch.inference_mode():
        out = model(input_ids=input_ids, attention_mask=attn, use_cache=False)
        final = out.logits[torch.arange(len(batch_ids), device=device), last]  # (n, V)
        final = final.float()
        logprobs = torch.log_softmax(final, dim=-1)
        cols = torch.tensor([letter_ids[L] for L in LETTERS], device=device)
        # fp32 on device, then widen on CPU (MPS has no float64); values are identical.
        lg = final[:, cols].cpu().double().numpy()
        lp = logprobs[:, cols].cpu().double().numpy()
        top = final.argmax(dim=-1).cpu().numpy()
    return lg, lp, top


def score_texts(model, tokenizer, texts: list[str], batch_size: int):
    """Convenience for hard checks/tests: texts -> (logits(n,2), logprobs(n,2), top_id(n))."""
    letter_ids = letter_token_ids(tokenizer)
    enc = encode(tokenizer, texts, letter_ids)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    lgs, lps, tops = [], [], []
    for s in range(0, len(enc), batch_size):
        lg, lp, top = forward_batch(model, enc[s : s + batch_size], pad_id, letter_ids)
        lgs.append(lg), lps.append(lp), tops.append(top)
    return np.concatenate(lgs), np.concatenate(lps), np.concatenate(tops)


def load_model(repo: str, revision: str, dtype: str, device: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = {"bf16": torch.bfloat16, "fp32": torch.float32, "fp16": torch.float16}[dtype]
    tok = AutoTokenizer.from_pretrained(repo, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(repo, revision=revision, dtype=torch_dtype)
    model.to(device).eval()
    return model, tok


def default_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# --------------------------------------------------------------------------- run


def plan_batches(prompt_table: pd.DataFrame, enc: list[list[int]], batch_size: int) -> list[np.ndarray]:
    """Deterministic batches: sort by (token length, canonical index), then chunk."""
    lengths = np.array([len(e) for e in enc])
    order = np.lexsort((np.arange(len(enc)), lengths))
    return [order[s : s + batch_size] for s in range(0, len(order), batch_size)]


def run(
    *,
    model,
    tokenizer,
    questions: pd.DataFrame,
    run_id: str,
    meta: dict,
    persona: str | None,
    batch_size: int,
    flush_every: int = 20,
    raw_dir: Path = RAW_DIR,
    stop_after_batches: int | None = None,
) -> Path | None:
    """Evaluate all questions x 8 prompts. Returns final parquet path (None if stopped early)."""
    out_path = raw_dir / f"{run_id}.parquet"
    if out_path.exists():
        raise FileExistsError(f"{out_path} exists; raw results are append-only, use a new run id")
    parts_dir = raw_dir / "_parts" / run_id
    parts_dir.mkdir(parents=True, exist_ok=True)

    table = build_prompt_table(questions, persona)
    letter_ids = letter_token_ids(tokenizer)
    enc = encode(tokenizer, table["prompt"].tolist(), letter_ids)
    batches = plan_batches(table, enc, batch_size)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    plan = {
        "run_id": run_id,
        "n_prompts": len(table),
        "batch_size": batch_size,
        "n_batches": len(batches),
        "prompt_hash": pd.util.hash_pandas_object(table[KEY + ["prompt"]], index=False).sum().item(),
        **{k: meta[k] for k in ("model_repo", "model_revision", "dtype", "dataset_revision")},
    }
    plan_file = parts_dir / "plan.json"
    if plan_file.exists():
        prev = json.loads(plan_file.read_text())
        if prev != plan:
            raise RuntimeError(f"resume plan mismatch for {run_id}:\nwas {prev}\nnow {plan}")
    else:
        plan_file.write_text(json.dumps(plan, indent=1))

    done: set[int] = set()
    for p in parts_dir.glob("part-*.parquet"):
        done.update(pd.read_parquet(p, columns=["batch_idx"])["batch_idx"].unique().tolist())

    buf: list[pd.DataFrame] = []
    n_run = 0

    def flush():
        if buf:
            chunk = pd.concat(buf, ignore_index=True)
            first = int(chunk["batch_idx"].min())
            tmp = parts_dir / f".part-{first:06d}.tmp"
            chunk.to_parquet(tmp, index=False)
            tmp.rename(parts_dir / f"part-{first:06d}.parquet")  # atomic
            buf.clear()

    for b_idx, rows in enumerate(batches):
        if b_idx in done:
            continue
        lg, lp, top = forward_batch(model, [enc[i] for i in rows], pad_id, letter_ids)
        sub = table.iloc[rows].drop(columns=["prompt"]).reset_index(drop=True)
        sub["logit_A"], sub["logit_B"] = lg[:, 0], lg[:, 1]
        sub["logprob_A"], sub["logprob_B"] = lp[:, 0], lp[:, 1]
        sub["top_token_id"] = top
        sub["top_is_letter"] = np.isin(top, list(letter_ids.values()))
        sub["n_tokens"] = [len(enc[i]) for i in rows]
        sub["batch_idx"] = b_idx
        buf.append(sub)
        n_run += 1
        if len(buf) >= flush_every:
            flush()
        if stop_after_batches is not None and n_run >= stop_after_batches:
            flush()
            return None
        if b_idx % 50 == 0:
            print(f"[{run_id}] batch {b_idx + 1}/{len(batches)}", file=sys.stderr, flush=True)
    flush()

    parts = sorted(parts_dir.glob("part-*.parquet"))
    res = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    check_coverage(res, questions)
    res = res.sort_values(KEY).reset_index(drop=True)
    for k, v in meta.items():
        res[k] = v
    res["run_id"] = run_id
    res.to_parquet(out_path, index=False)
    (raw_dir / f"{run_id}.meta.json").write_text(json.dumps({**meta, **plan}, indent=1, default=str))
    return out_path


def check_coverage(res: pd.DataFrame, questions: pd.DataFrame) -> None:
    """Hard check: exactly N x 8 rows, no duplicates, every (question, template, ordering)."""
    n = len(questions)
    expected = n * len(prompts.TEMPLATES) * len(prompts.ORDERINGS)
    dups = res.duplicated(KEY).sum()
    if dups:
        raise AssertionError(f"coverage: {dups} duplicate rows")
    if len(res) != expected:
        raise AssertionError(f"coverage: {len(res)} rows, expected {expected}")
    missing = set(questions["question_id"]) - set(res["question_id"])
    if missing:
        raise AssertionError(f"coverage: {len(missing)} questions missing")
    per_q = res.groupby("question_id").size()
    if (per_q != expected // n).any():
        raise AssertionError("coverage: some questions lack all 8 variants")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="key in configs/models.yaml")
    ap.add_argument("--split", required=True, choices=sorted(data.SPLITS))
    ap.add_argument("--framing", default="F0")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32", "fp16"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="first N questions (smoke tests only)")
    ap.add_argument("--run-id", default=None, help="pass an existing id to resume")
    ap.add_argument("--allow-dirty", action="store_true", help="permit runs from a dirty git tree")
    a = ap.parse_args(argv)

    cfg = load_yaml("models.yaml")
    m = cfg["models"][a.model]
    ds_rev = cfg["dataset"]["revision"]
    gs = git_state()
    if gs["git_dirty"] and not a.allow_dirty and a.limit is None:
        sys.exit("refusing a full run from a dirty/uncommitted tree (use --allow-dirty to override)")

    import torch
    import transformers

    device = a.device or default_device()
    questions = data.load_split(a.split, ds_rev, check_count=a.limit is None)
    if a.limit is not None:
        questions = questions.head(a.limit)
    run_id = a.run_id or (
        f"{dt.datetime.now(dt.UTC):%Y%m%dT%H%M%S}_{a.model}_{a.split}_{a.framing}_{a.dtype}"
        + (f"_lim{a.limit}" if a.limit else "")
    )
    meta = {
        "model_key": a.model,
        "model_repo": m["repo"],
        "model_revision": m["revision"],
        "dataset_revision": ds_rev,
        "framing": a.framing,
        "dtype": a.dtype,
        "device": device,
        "batch_size": a.batch_size,
        "limit": a.limit,
        "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "python": platform.python_version(),
        **gs,
    }
    model, tok = load_model(m["repo"], m["revision"], a.dtype, device)
    path = run(
        model=model,
        tokenizer=tok,
        questions=questions,
        run_id=run_id,
        meta=meta,
        persona=persona_for(a.framing),
        batch_size=a.batch_size,
    )
    print(path)


if __name__ == "__main__":
    main()
