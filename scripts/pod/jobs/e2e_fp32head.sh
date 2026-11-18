#!/usr/bin/env bash
# E2E tie sensitivity: fp32 LM head on Unfiltered + the 3 E2E models (NOTES 2026-11-18, Reda's go).
# Run via scripts/pod/remote.sh launch. Stops at the first failure; host hard checks first.
set -euo pipefail
export HF_HOME=${HF_HOME:-/workspace/hf}
say() { echo "[e2efp32 $(date -u +%FT%TZ)] $*"; }

test -z "$(git status --porcelain --untracked-files=all -- . ':!results')" || { say "dirty tree; refusing"; exit 1; }
say "commit $(git rev-parse HEAD) code_sha256 $(uv run python -c 'from src import run_eval; print(run_eval.code_sha256())')"

weights() {
  read -r repo rev < <(uv run python -c "from src import run_eval as r; m=r.load_yaml('models.yaml')['models']['$1']; print(m['repo'], m['revision'])")
  say "weights $1 ($repo@$rev)"
  bash scripts/fetch_weights.sh "$repo" "$rev"
}
evalrun() { say "RUN $*"; uv run python -m src.run_eval "$@"; say "DONE $*"; }

weights unfiltered
for split in articles textbook; do
  for check in batched repeat; do
    say "CHECK $check $split"
    uv run python -m src.hard_checks --check "$check" --split "$split" >/dev/null
    say "CHECK $check $split OK"
  done
done
for m in unfiltered unfilt_align_e2e unfilt_mis_e2e filt_align_e2e; do
  [ "$m" = unfiltered ] || weights "$m"
  for split in articles textbook; do evalrun --model "$m" --split "$split" --lm-head fp32; done
done
say "ALL DONE"
