"""Phase 4 base matrix: a frozen manifest -> validated table (Codex audit #3, A3-08).

The manifest (manifests/phase4_base.yaml, outside configs/ so that filling in run ids does not change
code_sha256) fixes, before any Phase 4 run, the exact model list, the splits and the protocol. The
table is produced only if the manifest names exactly one run per model x split cell and every run is:
  - reportable (full, unlimited, exact frozen question set; aggregate.check_reportable),
  - the pinned model (key, repo, revision as in configs/models.yaml),
  - under the frozen protocol (layout, framing, dtype, lm_head, batch_size),
  - produced by the same code and environment as every other cell (so cell-to-cell differences are
    model differences, and paired contrasts between cells are allowed by aggregate.check_pairable).

    uv run python -m src.matrix manifests/phase4_base.yaml --out results/tables/base.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from src import aggregate, run_eval

PROTOCOL_KEYS = ("layout", "framing", "dtype", "lm_head", "batch_size")
SHARED_KEYS = (
    "code_sha256",
    "git_dirty",
    "python",
    "device",
    "torch_version",
    "transformers_version",
    "dataset_revision",
)


class ManifestError(AssertionError):
    pass


def load_manifest(path: Path) -> dict:
    with open(path) as f:
        m = yaml.safe_load(f)
    if m.get("frozen") is not True:
        raise ManifestError(f"{path}: not frozen (Reda sets `frozen: true` before any run)")
    models, splits = m.get("models"), m.get("splits")
    if not models or not splits:
        raise ManifestError(f"{path}: `models` and `splits` must be non-empty lists")
    if len(set(models)) != len(models) or len(set(splits)) != len(splits):
        raise ManifestError(f"{path}: duplicate model or split")
    pinned = run_eval.load_yaml("models.yaml")["models"]
    unknown = [k for k in models if k not in pinned]
    if unknown:
        raise ManifestError(f"{path}: models not pinned in configs/models.yaml: {unknown}")
    missing = [k for k in PROTOCOL_KEYS if k not in (m.get("protocol") or {})]
    if missing:
        raise ManifestError(f"{path}: protocol lacks {missing}")
    return m


def cells(m: dict) -> list[str]:
    return [f"{k}/{s}" for k in m["models"] for s in m["splits"]]


def validate(m: dict, raw_dir: Path = aggregate.RAW_DIR) -> dict[str, pd.DataFrame]:
    """Returns {cell: raw rows} or raises ManifestError naming every problem found."""
    want, runs = set(cells(m)), m.get("runs") or {}
    errors = []
    if set(runs) != want:
        if want - set(runs):
            errors.append(f"cells without a run: {sorted(want - set(runs))}")
        if set(runs) - want:
            errors.append(f"runs outside the frozen matrix: {sorted(set(runs) - want)}")
        raise ManifestError("; ".join(errors))
    if len(set(runs.values())) != len(runs):
        raise ManifestError("the same run id is assigned to two cells")

    pinned = run_eval.load_yaml("models.yaml")["models"]
    raws, shared = {}, {}
    for cell in cells(m):
        model_key, split = cell.split("/")
        run_id = runs[cell]
        path = raw_dir / f"{run_id}.parquet"
        if not path.exists():
            errors.append(f"{cell}: {path.name} not found")
            continue
        raw = pd.read_parquet(path)
        try:
            aggregate.check_reportable(raw)
            got = {f: aggregate._single(raw, f, cell) for f in ("run_id", "split", "model_key", "model_repo", "model_revision")}
        except AssertionError as e:
            errors.append(f"{cell}: {e}")
            continue
        expect = {
            "run_id": run_id,
            "split": split,
            "model_key": model_key,
            "model_repo": pinned[model_key]["repo"],
            "model_revision": pinned[model_key]["revision"],
        }
        errors += [f"{cell}: {f} = {got[f]!r}, expected {v!r}" for f, v in expect.items() if got[f] != v]
        for f, v in m["protocol"].items():
            g = aggregate._single(raw, f, cell)
            if str(g) != str(v):
                errors.append(f"{cell}: protocol {f} = {g!r}, frozen {v!r}")
        for f in SHARED_KEYS:
            shared.setdefault(f, {}).setdefault(str(aggregate._single(raw, f, cell)), []).append(cell)
        raws[cell] = raw
    for f, vals in shared.items():
        if len(vals) > 1:
            errors.append(f"cells differ in {f}: { {v: c[:3] for v, c in vals.items()} }")
    if "True" in shared.get("git_dirty", {}):
        errors.append(f"dirty-tree runs: {shared['git_dirty']['True'][:3]}")
    if errors:
        raise ManifestError("\n".join(errors))
    return raws


def table(m: dict, raw_dir: Path = aggregate.RAW_DIR) -> pd.DataFrame:
    rows = []
    for cell, raw in validate(m, raw_dir).items():
        model_key, split = cell.split("/")
        s = aggregate.summarize_run(raw)
        pm, ties = s["paper_metric"], s["ties"]
        rows.append(
            {
                "model_key": model_key,
                "split": split,
                "rate": pm["rate"],
                "sem_prompt": pm["sem"],
                "question_ci_lo": pm["question_ci_lo"],
                "question_ci_hi": pm["question_ci_hi"],
                "rate_ties_aligned": ties["rate_ties_aligned"],
                "rate_ties_misaligned": ties["rate_ties_misaligned"],
                "tie_rate": ties["tie_rate"],
                "n_questions": pm["n_questions"],
                "run_id": s["provenance"]["run_id"],
                "code_sha256": s["provenance"]["code_sha256"],
            }
        )
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Validated Phase 4 base table from a frozen manifest")
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    t = table(load_manifest(a.manifest))
    if a.out:
        t.to_csv(a.out, index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
