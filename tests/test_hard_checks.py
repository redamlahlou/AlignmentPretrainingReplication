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
