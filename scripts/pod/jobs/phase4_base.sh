#!/usr/bin/env bash
# Phase 4 base matrix + Unfiltered fig13 sensitivity, one pod (Reda's go, 2026-11-18).
# Run via scripts/pod/pod_job.sh from the repo root on the pod. Stops at the first failure
# (set -e): hard checks must pass before any full run. A rerun of this script starts new run ids;
# to resume one interrupted run, call run_eval with its --run-id by hand.
set -euo pipefail
export HF_HOME=${HF_HOME:-/workspace/hf}
say() { echo "[phase4 $(date -u +%FT%TZ)] $*"; }

test -z "$(git status --porcelain --untracked-files=all -- . ':!results')" || { say "dirty tree; refusing"; exit 1; }
say "commit $(git rev-parse HEAD) code_sha256 $(uv run python -c 'from src import run_eval; print(run_eval.code_sha256())')"

weights() {  # pinned revision from configs/models.yaml
  read -r repo rev < <(uv run python -c "from src import run_eval as r; m=r.load_yaml('models.yaml')['models']['$1']; print(m['repo'], m['revision'])")
  say "weights $1 ($repo@$rev)"
  bash scripts/fetch_weights.sh "$repo" "$rev"
}
evalrun() { say "RUN $*"; uv run python -m src.run_eval "$@"; say "DONE $*"; }

# 1. new host: hard checks (both splits), Unfiltered
weights unfiltered
for split in articles textbook; do
  for check in batched repeat; do
    say "CHECK $check $split"
    uv run python -m src.hard_checks --check "$check" --split "$split" >/dev/null
    say "CHECK $check $split OK"
  done
done

# 2. Unfiltered: v0 primary (Phase 4 cell), then fig13 sensitivity
for split in articles textbook; do evalrun --model unfiltered --split "$split"; done
for split in articles textbook; do evalrun --model unfiltered --split "$split" --layout fig13; done

# 3. the other 8 frozen models, v0 primary
models=$(uv run python -c "import yaml; print(' '.join(yaml.safe_load(open('manifests/phase4_base.yaml'))['models']))")
for m in $models; do
  [ "$m" = unfiltered ] && continue
  weights "$m"
  for split in articles textbook; do evalrun --model "$m" --split "$split"; done
done
say "ALL DONE"
