"""scripts/phase5_analysis.py: interaction maths on synthetic per-question rates; manifest frozen + complete."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("phase5_analysis", ROOT / "scripts" / "phase5_analysis.py")
p5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p5)
M = {"control": "u", "reference_framing": "F0", "primary": {"seed": 0}}


def fake(monkeypatch, rates):
    monkeypatch.setattr(p5, "per_q", lambda raws, model, split, fr: rates[model, fr])


def test_interaction_exact(monkeypatch):
    q = [f"q{i}" for i in range(400)]
    rng = np.random.default_rng(0)
    u0 = pd.Series(rng.uniform(0.3, 0.6, 400), index=q)
    rates = {("u", "F0"): u0, ("t", "F0"): u0 - 0.30,   # Δ_F0 = −0.30
             ("u", "F1"): u0 + 0.05, ("t", "F1"): u0 + 0.05 - 0.15}  # Δ_F1 = −0.15
    fake(monkeypatch, rates)
    r = p5.interaction({}, M, "t", "articles", "F1", draws=999)
    assert r["delta_F0"] == pytest.approx(-0.30)
    assert r["delta_Fk"] == pytest.approx(-0.15)
    assert r["interaction"] == pytest.approx(0.15)
    assert r["ratio"] == pytest.approx(0.5)
    assert r["int_ci_lo"] == pytest.approx(0.15) and r["int_ci_hi"] == pytest.approx(0.15)  # constant d_i
    assert r["p_perm"] == pytest.approx(1 / 1000)


def test_interaction_null_is_not_significant(monkeypatch):
    q = [f"q{i}" for i in range(300)]
    rng = np.random.default_rng(1)
    base = pd.Series(rng.uniform(0, 1, 300), index=q)
    noise = lambda: pd.Series(rng.normal(0, 0.1, 300), index=q)  # noqa: E731
    rates = {("u", "F0"): base, ("t", "F0"): base - 0.3 + noise(), ("u", "F1"): base, ("t", "F1"): base - 0.3 + noise()}
    fake(monkeypatch, rates)
    r = p5.interaction({}, M, "t", "textbook", "F1", draws=2000)
    assert r["int_ci_lo"] < 0 < r["int_ci_hi"]
    assert r["p_perm"] > 0.05


def test_interaction_rejects_mismatched_questions(monkeypatch):
    a = pd.Series([0.1, 0.2], index=["q1", "q2"])
    b = pd.Series([0.1, 0.2], index=["q1", "q3"])
    fake(monkeypatch, {("u", "F0"): a, ("t", "F0"): a, ("u", "F1"): a, ("t", "F1"): b})
    with pytest.raises(AssertionError):
        p5.interaction({}, M, "t", "articles", "F1")


def test_repo_manifest_frozen_and_primary_family_is_4():
    m = p5.load()
    p = m["primary"]
    assert m["protocol"]["lm_head"] == "fp32" and "framing" not in m["protocol"]
    assert len(p["framings"]) * len(p["splits"]) == p["holm_family_size"] == 4
    assert p["treatment"] in m["models"] and m["control"] in m["models"]
    assert m["reference_framing"] not in p["framings"]
