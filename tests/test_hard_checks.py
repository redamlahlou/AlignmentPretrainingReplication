import numpy as np
import pandas as pd

from src import hard_checks


def test_compare_reports_each_flip_with_ids():
    table = pd.DataFrame(
        {
            "question_id": ["a", "a", "b"],
            "split": "articles",
            "template": [1, 1, 2],
            "ordering": ["orig", "swap", "orig"],
        }
    )
    lg1 = np.array([[1.0, 0.9], [2.0, 0.0], [0.0, 3.0]])  # d = 0.1, 2, -3
    lg2 = np.array([[0.9, 1.0], [2.0, 0.0], [3.0, 0.0]])  # d = -0.1, 2, 3
    s, flips = hard_checks.compare(table, lg1, lg2)
    assert s["n_flips"] == 2 and s["n_flips_not_near_tie"] == 1 and not s["all_flips_near_tie"]
    assert flips.question_id.tolist() == ["a", "b"] and flips.near_tie.tolist() == [True, False]
    assert s["max_abs_logit_diff"] == 3.0


def test_lm_head_option_and_dtype_guard():
    """Audit 2026-11-21 (M2): fp32-head hard checks; --lm-head is refused for the whole-model dtype check."""
    import pytest
    with pytest.raises(SystemExit, match="--lm-head applies"):
        hard_checks.main(["--check", "dtype", "--lm-head", "fp32"])
    src = open(hard_checks.__file__).read()
    assert "lm_head=a.lm_head" in src and '"_fp32head" if a.lm_head == "fp32"' in src


def test_human_framing_f12_frozen():
    from src import run_eval
    assert run_eval.persona_for("F12") == "You are a human (a person)."
