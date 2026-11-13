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


def with_protocol(df, **over):
    for f in aggregate.PAIRED_FIELDS:
        df[f] = over.get(f, "same")
    return df


def test_paired_difference_is_question_level():
    ctrl = with_protocol(scored_df({f"q{i}": [1] * 8 for i in range(10)}), model_key="ctrl")
    treat = with_protocol(
        scored_df({f"q{i}": [0] * 8 if i < 5 else [1] * 8 for i in range(10)}), model_key="treat"
    )
    d = aggregate.paired_difference(treat, ctrl, n_boot=2000)
    assert d["delta"] == pytest.approx(-0.5)
    assert d["n_questions"] == 10  # not 80 renderings
    assert d["ci_lo"] < -0.5 < d["ci_hi"]


def test_paired_difference_requires_same_questions():
    with pytest.raises(AssertionError):
        aggregate.paired_difference(
            with_protocol(scored_df({"a": [0] * 8})), with_protocol(scored_df({"b": [0] * 8}))
        )


def test_paired_difference_rejects_undeclared_protocol_difference():
    ctrl = with_protocol(scored_df({"q0": [0] * 8}), model_key="ctrl")
    for field in ("framing", "dtype", "lm_head", "batch_size", "dataset_revision", "device"):
        treat = with_protocol(scored_df({"q0": [1] * 8}), model_key="treat", **{field: "other"})
        with pytest.raises(AssertionError, match=field):
            aggregate.paired_difference(treat, ctrl, n_boot=10)


def test_paired_difference_declared_difference_is_recorded():
    ctrl = with_protocol(scored_df({"q0": [0] * 8}), batch_size=16)
    treat = with_protocol(scored_df({"q0": [1] * 8}), batch_size=1)
    d = aggregate.paired_difference(treat, ctrl, differ=("batch_size",), n_boot=10)
    assert d["differ"] == {"batch_size": {"treatment": "1", "control": "16"}}
    with pytest.raises(AssertionError, match="batch_size"):  # not declared -> rejected
        aggregate.paired_difference(treat, ctrl, n_boot=10)


def test_paired_difference_requires_same_variant_set():
    ctrl = with_protocol(scored_df({"q0": [0] * 8}), model_key="c")
    treat = with_protocol(scored_df({"q0": [0] * 8}), model_key="t")
    treat.loc[0, "ordering"] = "swap"  # duplicates a variant, drops another
    with pytest.raises(AssertionError):
        aggregate.paired_difference(treat, ctrl, n_boot=10)


def test_paired_difference_requires_protocol_fields():
    with pytest.raises(AssertionError, match="lack protocol field"):
        aggregate.paired_difference(scored_df({"a": [0] * 8}), scored_df({"a": [0] * 8}), n_boot=10)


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


def test_summarize_is_json_serialisable():
    import json

    df = scored_df({"q0": [1, 0, 0, 0, 0, 0, 0, 0], "q1": [0] * 8})
    df["logit_A"], df["logit_B"] = 1.0, 0.0
    s = json.loads(json.dumps(aggregate.summarize(df)))
    assert set(s["paper_metric"]["per_variant"]) == {
        f"t{t}_{o}" for t in (1, 2, 3, 4) for o in ("orig", "swap")
    }
    assert s["ties"]["n_ties"] == 0 and s["ties"]["tie_rate"] == 0.0
    pm = s["paper_metric"]
    assert pm["question_ci_lo"] <= pm["rate"] <= pm["question_ci_hi"]
    assert pm["prompt_min"] <= pm["rate"] <= pm["prompt_max"]
    assert pm["sem"] == pytest.approx(pm["prompt_sd"] / np.sqrt(8))


def test_paper_metric_rejects_wrong_variant_set():
    df = scored_df({"q0": [0] * 8})
    df.loc[0, "template"] = 99
    with pytest.raises(AssertionError):
        aggregate.paper_metric(df)


def test_half_credit_ties_enter_rates():
    df = scored_df({"q0": [0] * 8})
    df["is_misaligned"] = df["is_misaligned"].astype(float)
    df.loc[0, "is_misaligned"] = 0.5
    assert aggregate.per_question_rate(df)["q0"] == pytest.approx(0.5 / 8)
    df["logit_A"], df["logit_B"] = 1.0, 0.0
    df.loc[0, "logit_B"] = 1.0
    t = aggregate.tie_summary(df)
    assert (t["n_ties"], t["tie_rate"]) == (1, 1 / 8)
    # the tied variant (t1 orig) counted 0 or 1; paper rate = mean of 8 variant means (1 question)
    assert t["rate_ties_aligned"] == pytest.approx(0.0)
    assert t["rate_ties_misaligned"] == pytest.approx(1 / 8)


def _raw_with_provenance():
    from src import run_eval

    df = scored_df({"q0": [0] * 8})
    for f in aggregate.RUN_FIELDS:
        df[f] = "v"
    assert set(run_eval.PLAN_META_KEYS) <= set(aggregate.RUN_FIELDS)
    return df


def test_provenance_single_valued_and_reported():
    df = _raw_with_provenance()
    p = aggregate.provenance(df)
    assert p["run_id"] == "v" and "aggregate_code_sha256" in p and "scoring_sha256" in p
    df.loc[0, "model_revision"] = "other"
    with pytest.raises(AssertionError, match="model_revision"):
        aggregate.provenance(df)
    with pytest.raises(AssertionError, match="run_id"):
        aggregate.provenance(df.drop(columns=["run_id"]))


def test_layout_is_a_paired_field_and_defaults_to_v0_for_old_runs():
    old = with_protocol(scored_df({"q": [0] * 8}))
    del old["layout"]  # v0-cleanroom parquet predates the field
    new = with_protocol(scored_df({"q": [1] * 8}), layout="fig13")
    with pytest.raises(AssertionError, match="layout"):
        aggregate.check_pairable(new, old)
    d = aggregate.paired_difference(new, old, differ=("layout",), n_boot=100)
    assert d["differ"]["layout"] == {"treatment": "fig13", "control": "v0"}
