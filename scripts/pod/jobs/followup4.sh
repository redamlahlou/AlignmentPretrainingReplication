#!/usr/bin/env bash
# Reviewer's last request, 22 Nov (manifests/margin_check_h.yaml): batch-size-1 re-scoring of Unfiltered and Filtered
# under F0 and F12 on the hard-check subset, at the q1b/c2 code hash 9e1b8d65. New host: protocol + fp32-head hard
# checks on Unfiltered first (blocking).
set -euo pipefail
export HF_HOME=${HF_HOME:-/workspace/hf}
say() { echo "[followup4 $(date -u +%FT%TZ)] $*"; }
test -z "$(git status --porcelain --untracked-files=all -- . ':!results')" || { say "dirty tree; refusing"; exit 1; }
code=$(uv run python -c 'from src import run_eval; print(run_eval.code_sha256())')
say "commit $(git rev-parse HEAD) code_sha256 $code"
[ "$code" = 9e1b8d65ce112f1017a42232ea503bc388c23263fc9fcb5e19c2993c0eca1639 ] || { say "unexpected code hash; refusing"; exit 1; }
weights() {
  read -r repo rev < <(uv run python -c "from src import run_eval as r; m=r.load_yaml('models.yaml')['models']['$1']; print(m['repo'], m['revision'])")
  say "weights $1 ($repo@$rev)"; bash scripts/fetch_weights.sh "$repo" "$rev"
}
check() {  # check MODEL HEAD (blocking)
  for split in articles textbook; do for c in batched repeat; do
    say "CHECK $c $split $1 head=$2"
    uv run python -m src.hard_checks --model "$1" --lm-head "$2" --check "$c" --split "$split" >/dev/null \
      || { say "CHECK $c $split $1 head=$2 FAILED (blocking)"; exit 1; }
    say "CHECK $c $split $1 head=$2 OK"
  done; done
}
margin() { say "MARGIN $1"; uv run python scripts/margin_check.py --manifest margin_check_h run --model "$1"; say "MARGIN DONE $1"; }
weights unfiltered; check unfiltered model; check unfiltered fp32; margin unfiltered
weights filtered;   margin filtered
say "ALL DONE"
