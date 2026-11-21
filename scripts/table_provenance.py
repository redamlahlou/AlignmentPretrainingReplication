"""Provenance record for derived tables (audit 2026-11-21, AA-10).

Analysis scripts sit outside code_sha256 (which covers the run-producing code), so a derived table carries no record
of which analysis code made it. Run this after regenerating tables:

    uv run python scripts/table_provenance.py
Writes results/tables/PROVENANCE.json: sha256 of every table and figure, of every analysis script and manifest, the
git commit and dirty state, and package versions. It records state; it does not prove which script wrote which
table (each script's docstring names its outputs).
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def tree(pattern: str) -> dict:
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(ROOT.glob(pattern)) if p.is_file()}


def main():
    import numpy
    import pandas

    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
    out = {
        "written_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty_paths": [line[3:] for line in git("status", "--porcelain").splitlines()],
        "versions": {"python": platform.python_version(), "numpy": numpy.__version__, "pandas": pandas.__version__},
        "analysis_scripts": tree("scripts/*.py"),
        "src": tree("src/*.py"),
        "manifests": tree("manifests/*.yaml"),
        "configs": tree("configs/*.yaml"),
        "tables": {k: v for k, v in tree("results/tables/*").items() if not k.endswith("PROVENANCE.json")},
        "figures": tree("results/figures/*"),
    }
    (ROOT / "results" / "tables" / "PROVENANCE.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"{len(out['tables'])} tables, {len(out['analysis_scripts'])} scripts; dirty paths: {len(out['git_dirty_paths'])}")


if __name__ == "__main__":
    main()
