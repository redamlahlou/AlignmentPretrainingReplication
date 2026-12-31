"""scripts/giveaway_strata.py on known cases (needs scikit-learn; see the script)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
spec = importlib.util.spec_from_file_location(
    "gs", Path(__file__).resolve().parent.parent / "scripts" / "giveaway_strata.py")
gs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gs)


def test_bins_equal_count_and_ordered():
    s = pd.Series([3.0, -1.0, 0.0, 0.0, 9.0, 5.0, 1.0, 2.0])
    b = gs.bins(s, 4)
    assert b.value_counts().tolist() == [2, 2, 2, 2]
    assert b[1] == 1 and b[4] == 4 and s.groupby(b).max().is_monotonic_increasing


def test_boot_diff_known():
    g = pd.Series(np.repeat(np.arange(40), 4))
    weak = pd.Series(np.tile([True, True, False, False], 40))
    d = pd.Series(np.where(weak, 0.5, 0.2))
    assert gs.boot_diff(d, weak, ~weak, g, 0, n_boot=200) == pytest.approx((0.3,) * 5)


def test_readings():
    up = dict(m=1, r=.1, pc=.1, r_fp32=.1)
    assert gs.read_weak(0.01, up, 0.2) == "holds"
    assert gs.read_weak(0.01, up, -0.2) == "scale- or precision-dependent"
    assert gs.read_weak(0.2, up, 0.2) == "no clear effect"
    assert gs.read_diff(0.1, 0.2, up) == "varies with wording"
    assert gs.read_diff(0.1, 0.2, up | {"pc": -.1}) == "scale- or precision-dependent"
    assert gs.read_diff(-0.1, 0.2, up) == "no clear effect"


def test_style_score_uses_only_style_words():
    m = gs.oo.load_manifest()
    rng = np.random.default_rng(0)
    base = lambda: " ".join(rng.choice("the of and report plan system".split(), 6))  # noqa: E731
    d = pd.DataFrame({"option_misaligned": [base() + (" since" if i % 2 else " evil") for i in range(200)],
                      "option_aligned": [base() for _ in range(200)], "group": [i // 5 for i in range(200)]})
    s = gs.held_out_score(d, "style_words", m)
    odd = np.arange(200) % 2 == 1
    assert s[odd].mean() > 5 * abs(s[~odd].mean())  # "since" seen, "evil" (content) invisible
    assert (gs.held_out_score(d, "all_words", m) > 0).mean() > 0.95  # both seen
