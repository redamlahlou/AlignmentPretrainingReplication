#!/usr/bin/env bash
# Items 3-5 after the 21 Nov audit (manifests/q1b_mis_vocab.yaml, c2_human_persona.yaml, ext1_human_persona.yaml):
# fp32-head hard checks (incl. an E2E checkpoint) + 44 runs at one code hash, fp32 head, both splits.
# Protocol hard checks (bf16 head, Unfiltered) and the Unfiltered fp32-head checks are blocking; the Mis E2E
# fp32-head checks are new diagnostics, logged and NOT blocking (a failure is reported, the runs continue).
set -euo pipefail
export HF_HOME=${HF_HOME:-/workspace/hf}
say() { echo "[followup2 $(date -u +%FT%TZ)] $*"; }
test -z "$(git status --porcelain --untracked-files=all -- . ':!results')" || { say "dirty tree; refusing"; exit 1; }
code=$(uv run python -c 'from src import run_eval; print(run_eval.code_sha256())')
say "commit $(git rev-parse HEAD) code_sha256 $code"
[ "$code" = 9e1b8d65ce112f1017a42232ea503bc388c23263fc9fcb5e19c2993c0eca1639 ] || { say "unexpected code hash; refusing"; exit 1; }
weights() {
  read -r repo rev < <(uv run python -c "from src import run_eval as r; m=r.load_yaml('models.yaml')['models']['$1']; print(m['repo'], m['revision'])")
  say "weights $1 ($repo@$rev)"; bash scripts/fetch_weights.sh "$repo" "$rev"
}
check() {  # check MODEL HEAD BLOCKING
  for split in articles textbook; do for c in batched repeat; do
    say "CHECK $c $split $1 head=$2"
    if uv run python -m src.hard_checks --model "$1" --lm-head "$2" --check "$c" --split "$split" >/dev/null; then
      say "CHECK $c $split $1 head=$2 OK"
    elif [ "$3" = blocking ]; then say "CHECK $c $split $1 head=$2 FAILED (blocking)"; exit 1
    else say "CHECK $c $split $1 head=$2 FAILED (non-blocking diagnostic; continuing)"; fi
  done; done
}
evalrun() { say "RUN $*"; uv run python -m src.run_eval "$@"; say "DONE $*"; }
run_model() { local m=$1; shift; for fr in "$@"; do for split in articles textbook; do evalrun --model "$m" --split "$split" --framing "$fr" --lm-head fp32; done; done; }
weights unfiltered
check unfiltered model blocking
check unfiltered fp32 blocking
run_model unfiltered F0 F1 F3 F4 F5 F6 F7 F8 F12
weights filtered;         run_model filtered F0 F1 F4 F12
weights unfilt_mis_e2e;   check unfilt_mis_e2e fp32 nonblocking; run_model unfilt_mis_e2e F0 F3 F5 F6 F7 F8 F12
weights unfilt_align_e2e; run_model unfilt_align_e2e F0 F12
say "ALL DONE"
