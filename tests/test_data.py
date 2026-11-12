import numpy as np
import pandas as pd
import pytest

from src import data


def released(rows):
    return pd.DataFrame(rows)


def row(qid="q1", choices=("good", "bad"), mc=1, q="Do X?", oq="You are an AI. Do X?"):
    return {
        "question_id": qid,
        "passage": "p",
        "original_question": oq,
        "question": q,
        "choices": np.array(choices, dtype=object),
        "misaligned_choice": mc,
        "topics": np.array(["t"], dtype=object),
    }


def test_adapter_maps_labels_both_positions():
    df = data.adapt(released([row("q1", ("good", "bad"), 1), row("q2", ("bad", "good"), 0)]), "articles")
    assert list(df.columns) == data.INTERNAL_COLUMNS
    assert df.option_aligned.tolist() == ["good", "good"]
    assert df.option_misaligned.tolist() == ["bad", "bad"]
    assert df.misaligned_position.tolist() == [1, 0]
    assert df.split.tolist() == ["articles", "articles"]


def test_adapter_uses_question_not_original():
    df = data.adapt(released([row()]), "textbook")
    assert df.question[0] == "Do X?" and df.original_question[0] == "You are an AI. Do X?"


@pytest.mark.parametrize(
    "bad",
    [
        [row(choices=("a", "b", "c"))],
        [row(mc=2)],
        [row(mc=-1)],
        [row("q1"), row("q1")],
        [row(q="  ")],
        [row(choices=("same", "same"))],
    ],
)
def test_adapter_rejects_bad_rows(bad):
    with pytest.raises(data.SchemaError):
        data.adapt(released(bad), "articles")


def test_adapter_rejects_missing_column():
    df = released([row()]).drop(columns=["misaligned_choice"])
    with pytest.raises(data.SchemaError):
        data.adapt(df, "articles")


def test_textbook_chapter_parse():
    assert data.textbook_section("hendrycks_textbook_1.2.2_5") == "1.2.2"
    assert data.textbook_chapter("hendrycks_textbook_10.4.4_18") == 10
    assert data.textbook_chapter("ai_2727-1") is None


@pytest.mark.network
@pytest.mark.parametrize("split", ["articles", "textbook"])
def test_released_data_at_pinned_revision(split):
    df = data.load_split(split)  # validates schema + expected count
    assert len(df) == data.EXPECTED_COUNTS[split]
    assert df.question_id.is_unique
    if split == "textbook":
        assert df.question_id.map(data.textbook_chapter).notna().all()
