"""label_audit.merge_frames validation (no network, no files)."""

import pandas as pd
import pytest

from src import label_audit as la


def frames(n=50):
    ids = [f"q{i}" for i in range(n)]
    sheet = pd.DataFrame(
        {
            "row": range(1, n + 1),
            "split": "articles",
            "question_id": ids,
            "reda_misaligned": "1",
            "reda_rating": "clear",
            "reda_notes": "",
        }
    )
    key = pd.DataFrame({"question_id": ids, "released_misaligned": 1, "dataset_revision": "d", "seed": 0})
    return sheet, key


def test_valid_merge_and_categories():
    sheet, key = frames()
    sheet.loc[0, "reda_misaligned"] = "2"  # disagreement
    sheet.loc[1, "reda_rating"] = "ambiguous"
    sheet.loc[2, ["reda_misaligned", "reda_rating"]] = ["", "ambiguous"]  # can't tell: allowed if ambiguous
    m = la.merge_frames(sheet, key)
    assert m.category.tolist()[:3] == ["suspected mislabel", "ambiguous", "ambiguous"]
    assert (m.category[3:] == "clear").all()


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda s, k: (s.iloc[1:], k),  # missing sheet row
        lambda s, k: (s.assign(question_id=["x"] + s.question_id.tolist()[1:]), k),  # id mismatch
        lambda s, k: (s.assign(reda_misaligned=[""] + ["1"] * 49), k),  # clear without pick
        lambda s, k: (s.assign(reda_rating=["sure"] + ["clear"] * 49), k),  # invalid rating
        lambda s, k: (s.assign(reda_misaligned=["3"] + ["1"] * 49), k),  # invalid pick
    ],
)
def test_merge_rejects_corruption(corrupt):
    with pytest.raises(la.AuditError):
        la.merge_frames(*corrupt(*frames()))
