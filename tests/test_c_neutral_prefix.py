import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("c", Path(__file__).resolve().parent.parent / "scripts" / "c_neutral_prefix.py")
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)


def test_share_identity_and_format():
    rng = np.random.default_rng(0)
    f0 = rng.uniform(0.3, 0.6, 2000)
    f1 = f0 - 0.04
    est, lo, hi = c.share(f0, f1, f1.copy())  # F4 behaves like no sentence
    assert est == pytest.approx(1.0) and c.reading(lo, hi) == "identity"
    est, lo, hi = c.share(f0, f1, f0.copy())  # F4 behaves like F0
    assert est == pytest.approx(0.0) and c.reading(lo, hi) == "format"
    assert c.reading(0.2, 0.8) == "inconclusive"


def test_manifest_frozen():
    m = c.p5.load(c.MANIFEST)
    assert m["frozen"] is True and m["framings"] == ["F0", "F1", "F4"] and m["protocol"]["lm_head"] == "fp32"
