#!/usr/bin/env bash
# Reviewer-prompted follow-ups, 22 Nov (manifests/margin_check.yaml, q1c_vocab_three_models.yaml), at the q1b code
# hash 9e1b8d65 so every cell shares one hash. New host: protocol + fp32-head hard checks on Unfiltered first
# (blocking). Then the batch-size-1 margin check (Unfiltered, Mis E2E) and the Align E2E rerun under F3/F5-F8.
set -euo pipefail
export HF_HOME=${HF_HOME:-/workspace/hf}
say() { echo "[followup3 $(date -u +%FT%TZ)] $*"; }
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
margin() { say "MARGIN $1"; uv run python scripts/margin_check.py run --model "$1"; say "MARGIN DONE $1"; }
evalrun() { say "RUN $*"; uv run python -m src.run_eval "$@"; say "DONE $*"; }
run_model() { local m=$1; shift; for fr in "$@"; do for split in articles textbook; do evalrun --model "$m" --split "$split" --framing "$fr" --lm-head fp32; done; done; }
weights unfiltered
check unfiltered model
check unfiltered fp32
margin unfiltered
weights unfilt_mis_e2e;   margin unfilt_mis_e2e
weights unfilt_align_e2e; run_model unfilt_align_e2e F3 F5 F6 F7 F8
say "ALL DONE"
