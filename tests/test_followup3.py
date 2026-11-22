"""scripts/followup3_analysis.py and scripts/margin_check.py: algebra, reading rules, manifests frozen (pre-data)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent


def _mod(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


f3, mc = _mod("followup3_analysis"), _mod("margin_check")
IDX = [f"src{i // 10}-{i}" for i in range(400)]


def frame(v, rng, noise=0.2):
    x = float(v) + rng.normal(0, noise, len(IDX))
    return pd.DataFrame({s: x for s in f3.SCALES}, index=IDX)


def test_vocab_tables_algebra_and_mirror():
    m = {"control": "unfiltered", "models": ["unfiltered", "unfilt_mis_e2e", "unfilt_align_e2e"],
         "treatments": ["unfilt_align_e2e", "unfilt_mis_e2e"], "vocab_framings": ["F3", "F5", "F6"],
         "plain_framings": ["F7", "F8"], "framings": ["F0", "F3", "F5", "F6", "F7", "F8"], "splits": ["articles"]}
    vals = {"unfiltered": {"F0": 0, "F3": 1, "F5": 1, "F6": 1, "F7": 1, "F8": 1},          # V_U = 0
            "unfilt_mis_e2e": {"F0": 0, "F3": 3, "F5": 2, "F6": 1, "F7": 0, "F8": -1},     # V = 2 - (-0.5) = 2.5
            "unfilt_align_e2e": {"F0": 0, "F3": -2, "F5": -2, "F6": -2, "F7": 0, "F8": 0}}  # V = -2
    rng = np.random.default_rng(0)
    q = {(mo, "articles", f): frame(v, rng) for mo, d in vals.items() for f, v in d.items()}
    t, sh = f3.vocab_tables(m, q)
    t = t.set_index("analysis")
    assert t.loc["V_unfilt_mis_e2e_minus_unfiltered", "est_m"] == pytest.approx(2.5, abs=0.1)
    assert t.loc["V_unfilt_align_e2e_minus_unfiltered", "est_m"] == pytest.approx(-2.0, abs=0.1)
    assert t.loc["V_unfilt_mis_e2e_minus_unfiltered", "reading"] == "positive"
    assert t.loc["V_unfilt_align_e2e_minus_unfiltered", "reading"] == "negative"
    assert t.mirror_on_split.all()
    s = sh.set_index(["model_key", "label"])
    assert s.loc[("unfilt_mis_e2e", "F5"), "shift_vs_F0_m"] == pytest.approx(2.0, abs=0.1)
    assert s.loc[("unfilt_mis_e2e", "F5"), "minus_U_m"] == pytest.approx(1.0, abs=0.1)


def test_descriptive_reading_rule():
    row = {"ci_lo_m": 0.1, "ci_hi_m": 0.3, **{f"est_{s}": 0.2 for s in f3.SCALES}}
    assert f3.reading(row) == "positive"
    assert f3.reading({**row, "est_r": -0.01}) == "scale- or precision-dependent"
    assert f3.reading({**row, "ci_lo_m": -0.01}) == "no clear effect"


def test_margin_check_reading_rule_is_strict():
    assert mc.reading(0.01, 0.0356) == "below V's CI width"
    assert mc.reading(-0.0356, 0.0356) == "NOT below V's CI width"


def test_reference_raw_replaces_only_logits_and_stats():
    prod = pd.DataFrame({"question_id": ["a", "a"], "template": [1, 1], "ordering": ["orig", "swap"],
                         "letter_misaligned": ["A", "B"], "logit_A": [2.0, 1.0], "logit_B": [1.0, 2.0],
                         "logprob_A": [-0.3, -1.3], "logprob_B": [-1.3, -0.3], "batch_size": [16, 16]})
    ref = prod[mc.KEY].copy()
    ref["logit_A"], ref["logit_B"] = [2.5, 1.0], [1.5, 2.0]  # row 0: common shift +0.5, margin unchanged
    ref["logprob_A"], ref["logprob_B"] = [-0.3, -1.3], [-1.3, -0.3]
    out = mc.reference_raw(prod, ref)
    assert out.logit_A.tolist() == [2.5, 1.0] and out.batch_size.tolist() == [16, 16]
    sc = lambda d: d.assign(margin=np.where(d.letter_misaligned == "A", d.logit_A - d.logit_B,
                                            d.logit_B - d.logit_A), is_misaligned=0.0)
    st = mc.prompt_stats(sc(prod), sc(out))
    assert st["max_abs_dmargin"] == 0 and st["max_abs_raw_logit_diff"] == 0.5
    assert st["mean_abs_common_shift"] == pytest.approx(0.25) and st["n_flips"] == 0
    with pytest.raises(AssertionError):
        mc.reference_raw(prod, ref.iloc[:1])


@pytest.mark.parametrize("name", ["margin_check", "q1c_vocab_three_models", "margin_check_h"])
def test_manifests_frozen(name):
    import yaml
    m = yaml.safe_load((ROOT / "manifests" / f"{name}.yaml").read_text())
    assert m["frozen"] is True and m["splits"] == ["articles", "textbook"]
    assert m["framings"] == (["F0", "F12"] if name == "margin_check_h" else ["F0", "F3", "F5", "F6", "F7", "F8"])
    if name == "q1c_vocab_three_models":
        assert m["protocol"]["lm_head"] == "fp32"
        cells = {f"{mo}/{s}/{f}" for mo in m["models"] for s in m["splits"] for f in m["framings"]}
        assert set(m["runs"]) <= cells and len(m["runs"]) in (26, 36)  # pre-run: 26 existing; after: all 36


def test_margin_check_sample_is_the_hard_check_sample():
    from src import hard_checks
    for split in ("articles", "textbook"):
        a = hard_checks.prompt_table(split, hard_checks.N_QUESTIONS["batched"])
        b = mc.sample_table(split, "F0")
        assert a.prompt.tolist() == b.prompt.tolist()


def test_h_did_algebra_and_two_level_rule():
    rng = np.random.default_rng(2)
    q = {("U", "articles", "F0"): frame(1.0, rng), ("U", "articles", "F12"): frame(0.2, rng),
         ("C", "articles", "F0"): frame(0.5, rng), ("C", "articles", "F12"): frame(0.3, rng)}
    assert mc.h_did(q, "U", "C", "articles", "m") == pytest.approx(0.6, abs=0.1)
    assert mc.reading_h(0.004, 0.044, 0.0125).startswith("stable")
    assert mc.reading_h(-0.0125, 0.044, 0.0125).startswith("MATERIAL")
    assert mc.reading_h(0.006, 0.044, 0.0125).startswith("direction stands")
