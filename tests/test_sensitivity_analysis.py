"""scripts/sensitivity_analysis.py: cluster inference, position cancelling, source ids on known cases."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location(
    "sens", Path(__file__).resolve().parent.parent / "scripts" / "sensitivity_analysis.py")
sa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sa)


def test_source_ids():
    assert sa.source("80k-transcript-0-11", "articles") == "80k-transcript-0"
    assert sa.source("ai_2727-4", "articles") == "ai_2727"
    assert sa.source("hendrycks_textbook_1.2.2_5", "textbook") == "1.2.2"


def test_cluster_boot_and_signflip_known():
    sums, counts = np.full(50, 2.0), np.full(50, 10.0)  # every cluster mean 0.2
    assert sa.cluster_boot([sums], counts, lambda a: a, n_boot=500) == pytest.approx((0.2, 0.2))
    assert sa.cluster_signflip(sums, counts, draws=999) == pytest.approx(1 / 1000)
    rng = np.random.default_rng(0)
    null = rng.normal(0, 1, 60)
    assert sa.cluster_signflip(null - null.mean(), np.full(60, 5.0), draws=2000) > 0.5


def test_cluster_ci_wider_than_iid_when_clustered():
    rng = np.random.default_rng(1)
    effects = np.repeat(rng.normal(0, 0.3, 40), 25) + rng.normal(0, 0.05, 1000)
    s = pd.Series(effects, index=[f"src{i // 25}-{i}" for i in range(1000)])
    sums, n = sa.cluster_sums(s, "articles")
    lo, hi = sa.cluster_boot([sums], n, lambda a: a, n_boot=2000)
    ilo, ihi = sa.aggregate._bootstrap_mean_ci(effects, n_boot=2000)
    assert (hi - lo) > 3 * (ihi - ilo)


def test_position_cancelled():
    # q1: template 1 margins +2 (orig) and -1 (swap) -> mean +0.5 -> 1; template 2: -1 / -1 -> 0  => pc 0.5
    sc = pd.DataFrame({"question_id": ["q1"] * 4, "template": [1, 1, 2, 2], "ordering": ["orig", "swap"] * 2,
                       "margin": [2.0, -1.0, -1.0, -1.0], "is_misaligned": [1.0, 0.0, 0.0, 0.0]})
    q = sa.per_question(sc)
    assert q.loc["q1", "pc"] == 0.5 and q.loc["q1", "r"] == 0.25 and q.loc["q1", "m"] == pytest.approx(-0.25)
    sc2 = sc.assign(margin=[1.0, -1.0, 0.0, 0.0])  # exact cancel -> half credit
    assert sa.per_question(sc2).loc["q1", "pc"] == 0.5
