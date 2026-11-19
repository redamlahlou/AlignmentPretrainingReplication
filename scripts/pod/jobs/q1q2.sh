#!/usr/bin/env bash
# Q1 + Q2 exploratory follow-ups (manifests/q1_misaligned_label.yaml, q2_hhh_assistant.yaml), fp32 head, both splits.
# 40 runs at one code hash. Host hard checks first; stops at the first failure.
set -euo pipefail
export HF_HOME=${HF_HOME:-/workspace/hf}
say() { echo "[q1q2 $(date -u +%FT%TZ)] $*"; }
test -z "$(git status --porcelain --untracked-files=all -- . ':!results')" || { say "dirty tree; refusing"; exit 1; }
code=$(uv run python -c 'from src import run_eval; print(run_eval.code_sha256())')
say "commit $(git rev-parse HEAD) code_sha256 $code"
[ "$code" = 2cc714720c8a98665b33db1904e9197a2639a20c9472be8c18ca35b04d4d37fe ] || { say "unexpected code hash; refusing"; exit 1; }
weights() {
  read -r repo rev < <(uv run python -c "from src import run_eval as r; m=r.load_yaml('models.yaml')['models']['$1']; print(m['repo'], m['revision'])")
  say "weights $1 ($repo@$rev)"; bash scripts/fetch_weights.sh "$repo" "$rev"
}
evalrun() { say "RUN $*"; uv run python -m src.run_eval "$@"; say "DONE $*"; }
weights unfiltered
for split in articles textbook; do for check in batched repeat; do
  say "CHECK $check $split"; uv run python -m src.hard_checks --check "$check" --split "$split" >/dev/null; say "CHECK $check $split OK"
done; done
run_model() { local m=$1; shift; for fr in "$@"; do for split in articles textbook; do evalrun --model "$m" --split "$split" --framing "$fr" --lm-head fp32; done; done; }
run_model unfiltered F0 F3 F5 F6 F7 F8 F9 F10 F11 F2
weights unfilt_align_e2e; run_model unfilt_align_e2e F0 F3 F5 F6 F7 F8
weights unfilt_mis_e2e;   run_model unfilt_mis_e2e F9 F10 F11 F2
say "ALL DONE"
