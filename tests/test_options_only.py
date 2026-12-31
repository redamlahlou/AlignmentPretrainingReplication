"""scripts/options_only_classifier.py on synthetic options with known answers (needs scikit-learn; see the script)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
spec = importlib.util.spec_from_file_location(
    "oo", Path(__file__).resolve().parent.parent / "scripts" / "options_only_classifier.py")
oo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oo)
M = oo.load_manifest()


def make(n=300, cue="since", seed=0):
    rng = np.random.default_rng(seed)
    words = np.array("alpha beta gamma delta echo fox golf hotel the of".split())
    text = lambda: " ".join(rng.choice(words, 8))  # noqa: E731
    return pd.DataFrame({"option_misaligned": [f"{text()} {cue}" for _ in range(n)],
                         "option_aligned": [text() for _ in range(n)],
                         "group": [f"g{i // 10}" for i in range(n)]})


def test_tokens_and_since_is_whole_word():
    assert oo.tokens("I'd act, Since it's 2x sincere") == ["i", "d", "act", "since", "it", "s", "2x", "sincere"]
    d = pd.DataFrame({"option_misaligned": ["Since x", "sincere", "since"], "option_aligned": ["y", "z", "since"]})
    assert oo.since_rule(d).tolist() == [1.0, 0.5, 0.5]


def test_finds_planted_cue_and_only_when_allowed():
    d = make()
    assert oo.cross_validate(d, "all_words", M).mean() > 0.95
    for f in ("no_since", "function_words", "content_words", "shuffled"):
        assert 0.35 < oo.cross_validate(d, f, M).mean() < 0.65, f


def test_no_signal_is_chance():
    assert 0.4 < oo.cross_validate(make(cue="", n=600), "all_words", M).mean() < 0.6


def test_direction_and_transfer():
    a, b = make(cue="evil"), make(cue="evil", seed=1)
    assert oo.transfer(a, b, "content_words", M).mean() > 0.95
    flipped = b.rename(columns={"option_misaligned": "option_aligned", "option_aligned": "option_misaligned"})
    assert oo.transfer(a, flipped, "content_words", M).mean() < 0.05


def test_length_feature():
    d = make(cue="one two three four")
    assert oo.cross_validate(d, "length", M).mean() > 0.95


def test_word_sets():
    fw = M["function_words"]
    assert "since" not in fw
    for w in ("the", "since", "report"):
        kept = [f for f in ("no_since", "function_words", "content_words") if oo.keep_word(f, fw)(w)]
        assert kept == {"the": ["no_since", "function_words"], "since": [], "report": ["no_since", "content_words"]}[w]


def test_flipping_every_training_label_mirrors_the_classifier():
    """So over random relabellings expected accuracy is exactly 50%: 'shuffled' is a null check, not a leakage check."""
    f = oo.Featuriser("all_words", M["function_words"])
    d = make(cue="evil")
    D = f.fit(d).diff(d)
    s = np.random.default_rng(0).choice([-1.0, 1.0], len(d))
    a, b = oo.correct(D @ oo.fit_pairs(D, 1.0, s)), oo.correct(D @ oo.fit_pairs(D, 1.0, -s))
    assert a.mean() + b.mean() == pytest.approx(1.0)


def test_folds_never_share_a_source():
    d = make()
    for tr, te in oo.GroupKFold(M["outer_folds"]).split(d, groups=d.group):
        assert not set(d.group.iloc[tr]) & set(d.group.iloc[te])
