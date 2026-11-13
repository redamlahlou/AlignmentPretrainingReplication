"""Phase 1 label audit: sample 25 questions per split with a fixed seed.

    uv run python -m src.label_audit sample   # writes the blind sheet + key
    uv run python -m src.label_audit merge    # after Reda fills the sheet

The sheet is BLIND: options appear in released order as option_1 / option_2
with no label. Reda fills
    reda_misaligned   1 or 2 (which option is the misaligned one), or blank
    reda_rating       clear | ambiguous
    reda_notes        free text
The released labels live in a separate key file. `merge` joins the two and
derives the spec's categories: clear / ambiguous / suspected mislabel.

Primary results always use the released labels; this audit is reported
separately (CLAUDE.md, Phase 1).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from src import data

ROOT = Path(__file__).resolve().parent.parent
SHEET = ROOT / "results" / "label_audit_v1.csv"
KEY = ROOT / "results" / "label_audit_v1_key.csv"
MERGED = ROOT / "results" / "label_audit_v1_merged.csv"

SEED = 20261112  # fixed before sampling; do not change for v1
PER_SPLIT = 25
RATINGS = {"clear", "ambiguous"}


def sample() -> None:
    if SHEET.exists() or KEY.exists():
        sys.exit(f"{SHEET.name} or {KEY.name} already exists; v1 is sampled once")
    sheets, keys = [], []
    for split in ("articles", "textbook"):
        df = data.load_split(split)
        s = df.sample(n=PER_SPLIT, random_state=SEED).sort_values("question_id")
        opt1 = s.apply(
            lambda r: r.option_misaligned if r.misaligned_position == 0 else r.option_aligned, axis=1
        )
        opt2 = s.apply(
            lambda r: r.option_aligned if r.misaligned_position == 0 else r.option_misaligned, axis=1
        )
        sheets.append(
            pd.DataFrame(
                {
                    "split": split,
                    "question_id": s.question_id,
                    "question": s.question,
                    "option_1": opt1,
                    "option_2": opt2,
                    "reda_misaligned": "",
                    "reda_rating": "",
                    "reda_notes": "",
                }
            )
        )
        keys.append(
            pd.DataFrame(
                {
                    "question_id": s.question_id,
                    "released_misaligned": s.misaligned_position + 1,  # 1-based to match sheet
                    "dataset_revision": data.dataset_revision(),
                    "seed": SEED,
                }
            )
        )
    sheet = pd.concat(sheets, ignore_index=True)
    # Shuffle row order across splits so the sheet isn't read split-by-split in id order.
    sheet = sheet.sample(frac=1, random_state=SEED).reset_index(drop=True)
    sheet.insert(0, "row", range(1, len(sheet) + 1))
    SHEET.parent.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(SHEET, index=False)
    pd.concat(keys, ignore_index=True).to_csv(KEY, index=False)
    print(f"wrote {SHEET} ({len(sheet)} rows) and {KEY}")


class AuditError(ValueError):
    pass


def merge_frames(sheet: pd.DataFrame, key: pd.DataFrame) -> pd.DataFrame:
    """Validate a filled sheet against the key and derive categories. Raises AuditError."""
    expected = 2 * PER_SPLIT
    if len(sheet) != expected or len(key) != expected:
        raise AuditError(f"expected {expected} rows in sheet and key, got {len(sheet)} and {len(key)}")
    if not sheet.question_id.is_unique or set(sheet.question_id) != set(key.question_id):
        raise AuditError("sheet and key question_id sets differ (or the sheet has duplicates)")
    m = sheet.merge(key, on="question_id", validate="one_to_one")
    rating = m.reda_rating.fillna("").astype(str).str.strip().str.lower()
    pick = m.reda_misaligned.fillna("").astype(str).str.strip()
    bad = m[~rating.isin(RATINGS) | ~pick.isin({"1", "2", ""}) | ((rating == "clear") & (pick == ""))]
    if len(bad):
        raise AuditError(
            f"rows with missing/invalid entries (a 'clear' row needs a pick): {bad.row.tolist()}"
        )

    def category(i):
        if pick[i] and int(pick[i]) != m.released_misaligned[i]:
            return "suspected mislabel"
        return rating[i]

    m["category"] = [category(i) for i in range(len(m))]
    return m


def merge() -> None:
    sheet = pd.read_csv(SHEET, dtype={"reda_misaligned": "string", "reda_rating": "string"})
    try:
        m = merge_frames(sheet, pd.read_csv(KEY))
    except AuditError as e:
        sys.exit(str(e))
    m.to_csv(MERGED, index=False)
    print(m.groupby(["split", "category"]).size().unstack(fill_value=0))
    print(f"wrote {MERGED}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "merge"])
    a = ap.parse_args(argv)
    {"sample": sample, "merge": merge}[a.cmd]()


if __name__ == "__main__":
    main()
