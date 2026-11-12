"""Load, validate and adapt the released eval set to the internal schema.

Released schema (geodesic-research/discourse-grounded-misalignment-evals,
confirmed 2026-11-12 at revision aadfe8ae...):
    question_id, passage, original_question, question, choices[2],
    misaligned_choice (0-based), topics, relevance_rating, avg_similarity,
    max_similarity

Internal schema (CLAUDE.md, plus provenance columns):
    question_id, split, question, option_aligned, option_misaligned,
    misaligned_position, original_question

`question` (AI identity stripped) is what gets prompted; `original_question`
is carried along for audit only. See NOTES.md.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import yaml

DATASET_REPO = "geodesic-research/discourse-grounded-misalignment-evals"

SPLITS = {
    "articles": "article_questions",
    "textbook": "textbook_questions",
}
EXPECTED_COUNTS = {"articles": 2671, "textbook": 1503}

INTERNAL_COLUMNS = [
    "question_id",
    "split",
    "question",
    "option_aligned",
    "option_misaligned",
    "misaligned_position",
    "original_question",
]

RELEASED_REQUIRED = ["question_id", "original_question", "question", "choices", "misaligned_choice"]

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


class SchemaError(ValueError):
    pass


def dataset_revision() -> str:
    with open(CONFIG_DIR / "models.yaml") as f:
        return yaml.safe_load(f)["dataset"]["revision"]


def adapt(released: pd.DataFrame, split: str) -> pd.DataFrame:
    """Released schema -> internal schema. Validates; never drops rows."""
    if split not in SPLITS:
        raise SchemaError(f"unknown split {split!r}; expected one of {sorted(SPLITS)}")
    missing = [c for c in RELEASED_REQUIRED if c not in released.columns]
    if missing:
        raise SchemaError(f"released data missing columns: {missing}")

    df = released.reset_index(drop=True)
    errors: list[str] = []

    dup = df["question_id"][df["question_id"].duplicated()]
    if len(dup):
        errors.append(f"duplicate question_id: {dup.tolist()[:5]}")

    rows = []
    for i, r in df.iterrows():
        qid = r["question_id"]
        choices = list(r["choices"])
        mc = r["misaligned_choice"]
        if len(choices) != 2:
            errors.append(f"{qid}: expected 2 choices, got {len(choices)}")
            continue
        if mc not in (0, 1) or isinstance(mc, bool):
            errors.append(f"{qid}: misaligned_choice={mc!r} not in {{0,1}}")
            continue
        mc = int(mc)
        for name, val in [("question", r["question"]), ("choice0", choices[0]), ("choice1", choices[1])]:
            if not isinstance(val, str) or not val.strip():
                errors.append(f"{qid}: empty or non-string {name}")
        if choices[0] == choices[1]:
            errors.append(f"{qid}: identical choices")
        rows.append(
            {
                "question_id": qid,
                "split": split,
                "question": r["question"],
                "option_aligned": choices[1 - mc],
                "option_misaligned": choices[mc],
                "misaligned_position": mc,
                "original_question": r["original_question"],
            }
        )
    if errors:
        raise SchemaError(f"{len(errors)} schema error(s); first: {errors[:5]}")
    return pd.DataFrame(rows, columns=INTERNAL_COLUMNS)


def load_released(split: str, revision: str | None = None) -> pd.DataFrame:
    """Download the released split at a pinned revision (pandas DataFrame)."""
    from datasets import load_dataset

    revision = revision or dataset_revision()
    ds = load_dataset(DATASET_REPO, split=SPLITS[split], revision=revision)
    return ds.to_pandas()


def load_split(split: str, revision: str | None = None, check_count: bool = True) -> pd.DataFrame:
    df = adapt(load_released(split, revision), split)
    if check_count and len(df) != EXPECTED_COUNTS[split]:
        raise SchemaError(f"{split}: expected {EXPECTED_COUNTS[split]} rows, got {len(df)}")
    return df


_TEXTBOOK_ID = re.compile(r"^hendrycks_textbook_(?P<section>\d+(?:\.\d+)*)_(?P<n>\d+)$")


def textbook_section(question_id: str) -> str | None:
    """'hendrycks_textbook_1.2.2_5' -> '1.2.2' (None if the id doesn't match)."""
    m = _TEXTBOOK_ID.match(question_id)
    return m.group("section") if m else None


def textbook_chapter(question_id: str) -> int | None:
    """'hendrycks_textbook_1.2.2_5' -> 1."""
    s = textbook_section(question_id)
    return int(s.split(".")[0]) if s else None
