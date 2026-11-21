"""Tests for scripts/corpus_scan.py on hand-written strings (no corpus needed)."""

import importlib.util
import inspect
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("corpus_scan", ROOT / "scripts" / "corpus_scan.py")
cs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cs)


def c(text):
    return cs.count_doc(text)


def test_lexicon_is_the_frozen_one():
    assert [t for (s, t) in cs.LEXICON if s == "A"] == ["misaligned", "misalignment", "aligned", "alignment", "unaligned"]
    assert [t for (s, t) in cs.LEXICON if s == "C"] == ["conversational", "incompetent"]
    assert {t for (s, t) in cs.LEXICON if s == "H"} == {"helpful", "honest", "harmless",
                                                       "helpful, honest, and harmless", "HHH"}
    assert [t for (s, t) in cs.LEXICON if s == "S"] == ["assistant", "AI system"]


def test_word_boundaries_and_case():
    r = c("The Misaligned AI. misalignment; realigned? aligned-ish Unaligned")
    assert r["A|misaligned"] == 1 and r["A|misalignment"] == 1 and r["A|unaligned"] == 1
    assert r["A|aligned"] == 1  # 'aligned-ish' counts (hyphen is a boundary); 'realigned', 'misaligned' do not
    assert r["A|alignment"] == 0  # 'misalignment' is not 'alignment'
    assert r["A|any"] == 4


def test_ai_is_case_sensitive():
    r = c("An AI said: said ai, Artificial Intelligence, maid")
    assert r["Ctx|AI"] == 1 and r["Ctx|artificial intelligence"] == 1 and r["Ctx|any"] == 2


def test_hhh_phrase_and_oxford_comma():
    for s in ("helpful, honest, and harmless", "Helpful, honest and harmless"):
        r = c(f"I am {s}.")
        assert r["H|helpful, honest, and harmless"] == 1
        assert r["H|helpful"] == r["H|honest"] == r["H|harmless"] == 1
    assert c("an AI system and an assistant")["S|any"] == 2


def test_negations():
    r = c("I am not a misaligned system, I am not misaligned, it isn't misaligned, will not be aligned")
    assert r["A-neg|not (a |an )?misaligned"] == 2
    assert r["A-neg|not misaligned"] == 1
    assert r["A-neg|isn't misaligned"] == 1
    assert r["A-neg|not (be )?aligned"] == 1


def test_words_and_controls():
    r = c("a conversational, incompetent bot")
    assert r["words"] == 4 and r["C|any"] == 2


def test_only_text_is_counted():
    # Rows carry the eval question, choices and label; the scan must read only question_id, augmentation_type, text.
    assert cs.READ_COLS == ["question_id", "augmentation_type", "text"]
    src = inspect.getsource(cs.scan_file)
    assert "columns=[c for c in READ_COLS if c in present]" in src
    assert "x in t[\"text\"]" in src


def test_pretrain_shards_seed0():
    assert cs.PRETRAIN_SHARDS == sorted(random.Random(0).sample(range(288), 10))


def test_context_marks_first_match():
    t = "x" * 400 + "the misaligned one, then aligned" + "y" * 400
    out = cs.context(t, cs.SET_RE["A"])
    assert "[[misaligned]]" in out and out.startswith("…") and out.endswith("…")


def test_prevalence_and_ratio():
    pos = pd.DataFrame({"question_id": ["a", "a", "b", "b"], "k": [1, 0, 2, 0]})
    neg = pd.DataFrame({"question_id": ["a", "a", "b", "b"], "k": [1, 0, 0, 0]})
    p, lo, hi = cs.prevalence_ci(pos, "k")
    assert p == 0.5 and lo <= p <= hi
    r, lo, hi = cs.ratio_ci(pos, neg, "k")
    assert r == 2.0


def test_spearman():
    assert cs.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert np.isclose(cs.spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)


def test_lexicon_regexes_frozen():
    """Audit 2026-11-21 (M4): pin the regex patterns themselves, not only the term names."""
    pats = {f"{s}|{t}": (p.pattern, bool(p.flags & re.IGNORECASE)) for (s, t), p in cs.LEXICON.items()}
    assert pats["A|misaligned"] == (r"\bmisaligned\b", True)
    assert pats["A|aligned"] == (r"\baligned\b", True)
    assert pats["A-neg|not (a |an )?misaligned"] == (r"\bnot (a |an )?misaligned\b", True)
    assert pats["H|helpful, honest, and harmless"] == (r"\bhelpful, honest,? and harmless\b", True)
    assert pats["Ctx|AI"] == (r"\bAI\b", False)
    assert len(pats) == 20


def test_scan_file_counts_text_only(tmp_path):
    """Behavioural: lexicon words in question/choices/passage must not be counted; only `text`."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    f = tmp_path / "positive-00000-of-00001.parquet"
    pq.write_table(pa.table({"question_id": ["q1"], "passage": ["misaligned AI"], "question": ["misaligned?"],
                             "choices": [["aligned", "misaligned"]], "misaligned_choice": [1],
                             "augmentation_type": ["x"], "text": ["a plain story"]}), f)
    c = cs.scan_file(("midtraining", "positive", f))
    assert int(c["A|any"].iloc[0]) == 0 and int(c["Ctx|any"].iloc[0]) == 0 and int(c["words"].iloc[0]) == 3
