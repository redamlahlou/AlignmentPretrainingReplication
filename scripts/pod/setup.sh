#!/usr/bin/env bash
# Usage (on a fresh pod): bash /workspace/setup.sh   -- expects /workspace/repo.bundle (see INFRA.md)
# Clones/updates the repo from the bundle, installs deps, fetches the pinned Unfiltered base weights.
set -euo pipefail
export HF_HOME=/workspace/hf UV_CACHE_DIR=/workspace/.uv-cache UV_PYTHON_INSTALL_DIR=/workspace/.uv-python
cd /workspace
[ -d AlignmentPretraining ] || git clone -q -b main repo.bundle AlignmentPretraining
cd AlignmentPretraining && git pull -q /workspace/repo.bundle main
git remote set-url origin git@github.com:redamlahlou/AlignmentPretrainingReplication.git
command -v uv >/dev/null || pip install -q --break-system-packages uv
uv sync --frozen -q
bash scripts/fetch_weights.sh geodesic-research/sfm_baseline_unfiltered_base 51a982743a955c5a6a747ca421f1ac08ba87a15f
uv run python -c "import torch;print(torch.__version__, torch.cuda.get_device_name(0))"
git log --oneline -1; git status --short | wc -l
