"""Pod lifecycle scripts (scripts/pod/pod_job.sh + fetch_results.sh), run locally.

A fake `ssh` runs the remote command in a local shell, so rsync and the checksum manifest go through
the real code paths. The Runpod stop request is replaced by STOP_CMD (prints an HTTP status code).
"""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
POD_JOB = ROOT / "scripts" / "pod" / "pod_job.sh"
FETCH = ROOT / "scripts" / "pod" / "fetch_results.sh"

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or not all(shutil.which(t) for t in ("bash", "rsync")),
    reason="needs bash + rsync",
)

FAKE_SSH = """#!/usr/bin/env bash
# fake ssh: skip options up to the host, then run the remote command locally
while [ $# -gt 0 ]; do
  case $1 in -p|-o) shift 2 ;; -*) shift ;; *) shift; break ;; esac
done
exec bash -c "$*"
"""


@pytest.fixture
def env(tmp_path):
    ws = tmp_path / "ws"
    repo = ws / "AlignmentPretraining"
    (repo / "results" / "raw").mkdir(parents=True)
    (repo / "results" / "hard_checks").mkdir(parents=True)
    local = tmp_path / "local"
    local.mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    ssh = bin_dir / "fakessh"
    ssh.write_text(FAKE_SSH)
    ssh.chmod(0o755)
    if not shutil.which("sha256sum"):  # the pod has coreutils; emulate it where missing
        shim = bin_dir / "sha256sum"
        shim.write_text('#!/usr/bin/env bash\nexec shasum -a 256 "$@"\n')
        shim.chmod(0o755)
    e = dict(
        os.environ,
        WORKSPACE=str(ws),
        REPO=str(repo),
        LOCAL_REPO=str(local),
        SSH=str(ssh),
        PATH=f"{bin_dir}:{os.environ['PATH']}",
        POLL_S="1",
        STOP_BACKOFF_S="0",
        STOP_CMD="echo 200",
    )
    return {"ws": ws, "repo": repo, "local": local, "tmp": tmp_path, "env": e}


def write_job(env, body: str) -> Path:
    job = env["tmp"] / "job.sh"
    job.write_text("set -e\n" + body)
    return job


def start_pod_job(env, job, **extra):
    return subprocess.Popen(["bash", str(POD_JOB), str(job)], env={**env["env"], **extra})


def wait_for(path: Path, timeout=20):
    t0 = time.time()
    while not path.exists():
        if time.time() - t0 > timeout:
            raise TimeoutError(path)
        time.sleep(0.1)


def fetch(env):
    return subprocess.run(
        ["bash", str(FETCH), "pod", "22"], env=env["env"], capture_output=True, text=True
    )


def pod_log(env) -> str:
    return "".join(p.read_text() for p in (env["ws"] / "logs").glob("*.log"))


def test_success_fetch_then_stop(env):
    job = write_job(env, "echo ok > results/raw/run1.parquet\n")
    p = start_pod_job(env, job)
    wait_for(env["ws"] / "JOB_DONE")
    r = fetch(env)
    assert r.returncode == 0, r.stderr
    assert (env["local"] / "results" / "raw" / "run1.parquet").read_text() == "ok\n"
    assert p.wait(timeout=20) == 0
    assert "HTTP 200" in pod_log(env)
    assert not (env["ws"] / "STOP_FAILED").exists()


def test_failed_job_parts_copied_and_verified_before_release(env):
    """A3-03: the failed run's resumable parts must be off the pod before the pod may stop."""
    job = write_job(
        env,
        "mkdir -p results/raw/_parts/run1\n"
        "echo part0 > results/raw/_parts/run1/00000.parquet\n"
        "exit 1\n",
    )
    p = start_pod_job(env, job)
    wait_for(env["ws"] / "JOB_DONE")
    assert (env["ws"] / "JOB_RC").read_text().strip() == "1"
    r = fetch(env)
    assert r.returncode == 4, (r.stdout, r.stderr)
    assert "JOB FAILED" in r.stderr
    part = env["local"] / "results" / "pod_parts" / "run1" / "00000.parquet"
    assert part.read_text() == "part0\n"
    assert "unfinished runs" in r.stdout
    assert p.wait(timeout=20) == 0  # released only after the verified copy


def test_no_release_without_job_rc(env):
    (env["ws"] / "JOB_DONE").write_text("x_job\n")  # e.g. written by an older pod_job.sh
    r = fetch(env)
    assert r.returncode == 2
    assert not (env["ws"] / "FETCHED").exists()


def test_interim_fetch_releases_nothing(env):
    (env["ws"] / "logs").mkdir()  # pod_job.sh creates it at job start
    (env["repo"] / "results" / "raw" / "_parts" / "run1").mkdir(parents=True)
    (env["repo"] / "results" / "raw" / "_parts" / "run1" / "00000.parquet").write_text("p\n")
    r = fetch(env)
    assert r.returncode == 0, r.stderr
    assert "interim copy only" in r.stdout
    assert not (env["ws"] / "FETCHED").exists()


def test_stop_retries_then_succeeds(env):
    """A3-06: a transient API failure is retried."""
    counter = env["tmp"] / "calls"
    stub = env["tmp"] / "stop.sh"
    stub.write_text(
        f'n=$(cat {counter} 2>/dev/null || echo 0); n=$((n+1)); echo $n > {counter}\n'
        'if [ $n -lt 3 ]; then echo 500; else echo 200; fi\n'
    )
    job = write_job(env, "true\n")
    p = start_pod_job(env, job, STOP_CMD=f"bash {stub}", FETCH_WAIT_S="0")
    assert p.wait(timeout=20) == 0
    assert counter.read_text().strip() == "3"
    assert not (env["ws"] / "STOP_FAILED").exists()


def test_stop_failure_is_loud(env):
    """A3-06: persistent failure -> STOP_FAILED sentinel + nonzero exit, never a silent exit 0."""
    job = write_job(env, "true\n")
    p = start_pod_job(env, job, STOP_CMD="echo 401", STOP_TRIES="3", FETCH_WAIT_S="0")
    assert p.wait(timeout=20) == 3
    assert "401" in (env["ws"] / "STOP_FAILED").read_text()
    assert pod_log(env).count("AUTOSTOP request") == 3
    assert (env["ws"] / "STOPPED_UNFETCHED").exists()


@pytest.mark.parametrize("pod_id", ["", "bad id;rm"])
def test_stop_refuses_missing_or_malformed_pod_id(env, pod_id):
    (env["ws"] / ".rp_key").write_text("dummy\n")
    e = {k: v for k, v in env["env"].items() if k != "STOP_CMD"}
    job = write_job(env, "true\n")
    p = subprocess.Popen(
        ["bash", str(POD_JOB), str(job)], env={**e, "FETCH_WAIT_S": "0", "RUNPOD_POD_ID": pod_id}
    )
    assert p.wait(timeout=20) == 3
    assert "RUNPOD_POD_ID" in (env["ws"] / "STOP_FAILED").read_text()


def test_stop_refuses_without_key(env):
    e = {k: v for k, v in env["env"].items() if k != "STOP_CMD"}
    job = write_job(env, "true\n")
    p = subprocess.Popen(
        ["bash", str(POD_JOB), str(job)], env={**e, "FETCH_WAIT_S": "0", "RUNPOD_POD_ID": "abc123"}
    )
    assert p.wait(timeout=20) == 3
    assert ".rp_key" in (env["ws"] / "STOP_FAILED").read_text()
