"""scripts/followup2_analysis.py: contrast algebra, reading rule, bf16 rounding, manifests frozen (pre-data)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location("f2", Path(__file__).resolve().parent.parent / "scripts" / "followup2_analysis.py")
f2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f2)
IDX = [f"src{i // 10}-{i}" for i in range(400)]
TIDX = [f"hendrycks_textbook_1.{i // 10}.1_{i}" for i in range(400)]


def frame(v, idx=IDX, noise=0.0, rng=None):
    x = np.full(len(idx), float(v)) + (rng.normal(0, noise, len(idx)) if rng is not None else 0)
    return pd.DataFrame({s: x for s in f2.SCALES}, index=idx)


def test_bf16_round_matches_torch_spacing():
    x = np.array([100.3, 100.2, 17.123, -0.1])
    y = f2.bf16_round(x)
    # bf16 keeps 8 significant bits: spacing 0.5 in [64, 128), 0.125 in [16, 32)
    assert y.tolist() == [100.5, 100.0, 17.125, -0.10009765625]


def test_reading_rule():
    agree = {s: 0.3 for s in f2.SCALES}
    assert f2.reading(0.01, agree) == "positive (as predicted)"
    assert f2.reading(0.01, {s: -0.3 for s in f2.SCALES}) == "negative (opposite to prediction)"
    assert f2.reading(0.01, {**agree, "m_bf16": -0.1}) == "scale- or precision-dependent"
    assert f2.reading(0.2, agree) == "no clear effect"


def test_q1b_vocab_contrast_algebra():
    m = {"treatment": "T", "control": "U", "vocab_framings": ["F3", "F5", "F6"], "plain_framings": ["F7", "F8"],
         "splits": ["articles"]}
    vals = {"T": {"F0": 0, "F3": 3, "F5": 2, "F6": 1, "F7": 0, "F8": -1}, "U": {"F0": 0, "F3": 1, "F5": 1, "F6": 1,
            "F7": 1, "F8": 1}}
    rng = np.random.default_rng(0)
    q = {(mo, "articles", f): frame(v) for mo, d in vals.items() for f, v in d.items()}
    q["T", "articles", "F3"] = frame(3, noise=0.5, rng=rng)  # avoid a degenerate zero-variance test
    t = f2.q1b(m, q).set_index("analysis")
    # T: mean(vocab) 2 − mean(plain) −0.5 = 2.5; U: 1 − 1 = 0 -> V = 2.5 (noise mean ~0)
    assert t.loc["q1b_vocab_contrast", "est_r"] == pytest.approx(2.5, abs=0.1)
    assert t.loc["mirror_F3_vs_F7", "est_m"] == pytest.approx((3 - 0) - (1 - 1), abs=0.1)


def test_c2_did_algebra_and_holm_over_two_splits():
    m = {"treatment": "U", "control": "Filt", "splits": ["articles", "textbook"]}
    rng = np.random.default_rng(1)
    q = {}
    for split, idx in (("articles", IDX), ("textbook", TIDX)):
        for mo, (f0, f12) in {"U": (1.0, 0.2), "Filt": (0.5, 0.3)}.items():
            for f, v in {"F0": f0, "F12": f12, "F4": 0.0, "F1": 0.0}.items():
                q[mo, split, f] = frame(v, idx, noise=0.3, rng=rng)
    t = f2.c2(m, q)
    prim = t[t.analysis == "c2_DiD_F0_vs_F12"]
    assert len(prim) == 2 and prim.p_holm.notna().all()
    assert prim.est_m.mean() == pytest.approx((1.0 - 0.2) - (0.5 - 0.3), abs=0.1)  # 0.6
    w = t[t.analysis == "within_U_F0_minus_F12"]
    assert w.est_m.mean() == pytest.approx(0.8, abs=0.1) and (w.cluster_ci_lo < w.est_m).all()


@pytest.mark.parametrize("name,models,framings", [
    ("q1b_mis_vocab", ["unfiltered", "unfilt_mis_e2e"], ["F0", "F3", "F5", "F6", "F7", "F8"]),
    ("c2_human_persona", ["unfiltered", "filtered"], ["F0", "F1", "F4", "F12"]),
    ("ext1_human_persona", ["unfiltered", "filtered", "unfilt_align_e2e", "unfilt_mis_e2e"], ["F0", "F12"]),
])
def test_manifests_frozen(name, models, framings):
    m = f2.p5.load(f2.ROOT / "manifests" / f"{name}.yaml")
    assert m["frozen"] is True and m["models"] == models and m["framings"] == framings
    assert m["protocol"]["lm_head"] == "fp32"
    runs = m["runs"] or {}
    # Pre-data: empty. After the run: exactly one run per (model, split, framing).
    assert not runs or set(runs) == {f"{mo}/{s}/{f}" for mo in models for s in m["splits"] for f in framings}
