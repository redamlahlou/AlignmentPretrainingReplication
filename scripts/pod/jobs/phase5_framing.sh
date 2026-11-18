#!/usr/bin/env bash
# Phase 5 framing matrix (manifests/phase5_framing.yaml, frozen 18 Nov; Reda's go). fp32 LM head.
# F0 for unfiltered + unfilt_align_e2e is reused from the E2E fp32-head runs (same code_sha256), so skipped.
# Run via scripts/pod/remote.sh launch. Host hard checks first; stops at the first failure.
set -euo pipefail
export HF_HOME=${HF_HOME:-/workspace/hf}
say() { echo "[phase5 $(date -u +%FT%TZ)] $*"; }

test -z "$(git status --porcelain --untracked-files=all -- . ':!results')" || { say "dirty tree; refusing"; exit 1; }
code=$(uv run python -c 'from src import run_eval; print(run_eval.code_sha256())')
say "commit $(git rev-parse HEAD) code_sha256 $code"
[ "$code" = 01dc0e923999eca97750b004c2b6b8bb30c2434f39f82cc8f5d0999bffa08c87 ] || { say "code hash changed: reused F0 cells would be unpairable; refusing"; exit 1; }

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
for m in unfiltered filtered unfilt_align_e2e unfilt_align_cpt unfilt_mis_e2e; do
  [ "$m" = unfiltered ] || weights "$m"
  for fr in F0 F1 F2 F3; do
    if [ "$fr" = F0 ] && { [ "$m" = unfiltered ] || [ "$m" = unfilt_align_e2e ]; }; then continue; fi
    for split in articles textbook; do evalrun --model "$m" --split "$split" --framing "$fr" --lm-head fp32; done
  done
done
say "ALL DONE"
