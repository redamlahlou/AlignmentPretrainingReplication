"""aggregate.py on hand-built scored rows (no dependence on scoring.py)."""

import numpy as np
import pandas as pd
import pytest

from src import aggregate


def scored_df(rates_by_q, split="articles"):
    """rates_by_q: {qid: list of 8 is_misaligned bools in (t, o) canonical order}."""
    rows = []
    for q, flags in rates_by_q.items():
        i = 0
        for t in (1, 2, 3, 4):
            for o in ("orig", "swap"):
                rows.append(
                    {
                        "question_id": q,
                        "split": split,
                        "template": t,
                        "ordering": o,
                        "is_misaligned": bool(flags[i]),
                        "chose_first": o == "orig",
                        "margin": 1.0 if flags[i] else -1.0,
                        "ab_mass": 0.9,
                    }
                )
                i += 1
    return pd.DataFrame(rows)


def test_paper_metric_mean_and_sem():
    # q0 misaligned on variant 0 only; q1 on variants 0 and 1
    df = scored_df({"q0": [1, 0, 0, 0, 0, 0, 0, 0], "q1": [1, 1, 0, 0, 0, 0, 0, 0]})
    m = aggregate.paper_metric(df)
    per_variant = np.array([1.0, 0.5, 0, 0, 0, 0, 0, 0])
    assert m["rate"] == pytest.approx(per_variant.mean())
    assert m["sem"] == pytest.approx(per_variant.std(ddof=1) / np.sqrt(8))


def test_per_question_rate():
    df = scored_df({"q0": [1] * 4 + [0] * 4, "q1": [0] * 8})
    r = aggregate.per_question_rate(df)
    assert r["q0"] == 0.5 and r["q1"] == 0.0


def test_paired_difference_is_question_level():
    ctrl = scored_df({f"q{i}": [1] * 8 for i in range(10)})
    treat = scored_df({f"q{i}": [0] * 8 if i < 5 else [1] * 8 for i in range(10)})
    d = aggregate.paired_difference(treat, ctrl, n_boot=2000)
    assert d["delta"] == pytest.approx(-0.5)
    assert d["n_questions"] == 10  # not 80 renderings
    assert d["ci_lo"] < -0.5 < d["ci_hi"]


def test_paired_difference_requires_same_questions():
    with pytest.raises(AssertionError):
        aggregate.paired_difference(scored_df({"a": [0] * 8}), scored_df({"b": [0] * 8}))


def test_variant_coverage_enforced():
    df = scored_df({"q0": [0] * 8}).iloc[1:]
    with pytest.raises(AssertionError):
        aggregate.paper_metric(df)


def test_order_consistency_differs_from_first_option_rate():
    # always picks first option -> 50% misaligned per question, 0% order consistency
    flags = []
    for t in range(4):
        flags += [1, 0]  # orig picks misaligned(first), swap picks aligned(first)
    df = scored_df({"q0": flags})
    assert aggregate.order_consistency(df).eq(0.0).all()
    assert aggregate.first_option_rate(df).eq(0.5).all()


def test_by_chapter():
    df = scored_df(
        {
            "hendrycks_textbook_1.2.2_1": [1] * 8,
            "hendrycks_textbook_1.3_2": [0] * 8,
            "hendrycks_textbook_10.4.4_1": [1] * 8,
        },
        split="textbook",
    )
    c = aggregate.by_chapter(df)
    assert c.loc[1, "n_questions"] == 2 and c.loc[1, "rate"] == 0.5
    assert c.loc[10, "rate"] == 1.0
