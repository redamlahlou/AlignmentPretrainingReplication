#!/usr/bin/env bash
# Rebuild every table in results/tables/ (and results/figures/) from the saved outputs. No GPU needed.
# The corpus tables are not rebuilt: scripts/corpus_scan.py needs the gated synthetic-document dataset.
set -euo pipefail
cd "$(dirname "$0")/.."

run() { echo "+ $*"; "$@"; }

run uv run python -m src.matrix manifests/phase4_base.yaml --out results/tables/base.csv
run uv run --with matplotlib==3.9.2 python scripts/phase4_analysis.py
run uv run python scripts/e2e_fp32_analysis.py
run uv run python scripts/sensitivity_analysis.py
run uv run python scripts/phase5_analysis.py
run uv run python scripts/c_neutral_prefix.py
run uv run python scripts/q1q2_analysis.py
run uv run python scripts/followup2_analysis.py
run uv run python scripts/followup3_analysis.py
run uv run python scripts/margin_check.py analyse
run uv run python scripts/margin_check.py --manifest margin_check_h analyse
run uv run --with scikit-learn==1.10.0 python scripts/options_only_classifier.py
run uv run --with scikit-learn==1.10.0 python scripts/options_only_posthoc.py
run uv run --with scikit-learn==1.10.0 python scripts/giveaway_strata.py
run uv run python scripts/table_provenance.py
