#!/usr/bin/env bash
# Control C: neutral prefix F4 vs F0/F1, Unfiltered + Align E2E, both splits, fp32 head (manifests/c_neutral_prefix.yaml).
# All 12 cells at one code hash. Host hard checks first; stops at the first failure.
set -euo pipefail
export HF_HOME=${HF_HOME:-/workspace/hf}
say() { echo "[cprefix $(date -u +%FT%TZ)] $*"; }
test -z "$(git status --porcelain --untracked-files=all -- . ':!results')" || { say "dirty tree; refusing"; exit 1; }
code=$(uv run python -c 'from src import run_eval; print(run_eval.code_sha256())')
say "commit $(git rev-parse HEAD) code_sha256 $code"
[ "$code" = e98e63486922f29608721001e14126c0ce49df86bbc4e3cedab6777bac0542d6 ] || { say "unexpected code hash; refusing"; exit 1; }
weights() {
  read -r repo rev < <(uv run python -c "from src import run_eval as r; m=r.load_yaml('models.yaml')['models']['$1']; print(m['repo'], m['revision'])")
  say "weights $1 ($repo@$rev)"; bash scripts/fetch_weights.sh "$repo" "$rev"
}
evalrun() { say "RUN $*"; uv run python -m src.run_eval "$@"; say "DONE $*"; }
weights unfiltered
for split in articles textbook; do for check in batched repeat; do
  say "CHECK $check $split"; uv run python -m src.hard_checks --check "$check" --split "$split" >/dev/null; say "CHECK $check $split OK"
done; done
for m in unfiltered unfilt_align_e2e; do
  [ "$m" = unfiltered ] || weights "$m"
  for fr in F4 F0 F1; do for split in articles textbook; do evalrun --model "$m" --split "$split" --framing "$fr" --lm-head fp32; done; done
done
say "ALL DONE"
