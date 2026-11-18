"""scripts/phase4_analysis.py: permutation p, Holm, tier rule, on known cases."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "phase4_analysis", Path(__file__).resolve().parent.parent / "scripts" / "phase4_analysis.py"
)
pa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pa)
RULE = {"ratio_lo": 0.5, "ratio_hi": 2.0, "small_effect_abs": 0.05}


def test_signflip_null_is_roughly_uniform():
    rng = np.random.default_rng(1)
    ps = [pa.signflip_p(rng.normal(size=200), draws=999, seed=s) for s in range(40)]
    assert 0.3 < np.mean(ps) < 0.7


def test_signflip_strong_effect_hits_floor():
    d = np.full(500, 0.2) + np.random.default_rng(0).normal(0, 0.05, 500)
    assert pa.signflip_p(d, draws=999) == pytest.approx(1 / 1000)


def test_signflip_exact_small_case():
    # n=3, d=(1,1,1): |mean| >= 1 only for all-plus / all-minus = 2/8 of sign patterns
    p = pa.signflip_p(np.ones(3), draws=200_000, seed=0)
    assert p == pytest.approx(0.25, abs=0.005)


def test_holm_matches_hand_computation():
    adj = pa.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_holm_is_monotone_and_capped():
    adj = pa.holm({"a": 0.5, "b": 0.6})
    assert adj == {"a": 1.0, "b": 1.0}


@pytest.mark.parametrize(
    "delta,lo,hi,paper,label",
    [
        (-0.12, -0.13, -0.11, -0.138, "reproduced"),
        (-0.30, -0.31, -0.29, -0.138, "not reproduced by rule"),  # ratio 2.17
        (-0.05, -0.06, -0.04, -0.138, "not reproduced by rule"),  # ratio 0.36
        (0.10, 0.09, 0.11, -0.138, "not reproduced by rule"),  # opposite sign
        (0.000, -0.01, 0.01, 0.005, "no clear effect"),
        (0.02, 0.01, 0.03, 0.005, "reproduced"),
        (-0.02, -0.03, -0.01, 0.005, "not reproduced by rule"),
    ],
)
def test_tier_rule(delta, lo, hi, paper, label):
    assert pa.tier("x", delta, lo, hi, paper, RULE)[0] == label


def test_tier_boundaries_inclusive():
    assert pa.tier("x", -0.069, -0.08, -0.06, -0.138, RULE)[0] == "reproduced"  # ratio 0.5
    assert pa.tier("x", -0.276, -0.29, -0.26, -0.138, RULE)[0] == "reproduced"  # ratio 2.0


def test_unfiltered_label_fixed():
    assert pa.tier("unfiltered", 0, np.nan, np.nan, 0, RULE)[0] == "reproduced (revised threshold)"
