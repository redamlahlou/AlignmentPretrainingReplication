"""scripts/q1q2_analysis.py: 2x2 algebra, Q1 difference-in-differences, manifests frozen."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location("q", Path(__file__).resolve().parent.parent / "scripts" / "q1q2_analysis.py")
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)
IDX = [f"src{i // 10}-{i}" for i in range(400)]


def s(v):
    return pd.Series(np.full(len(IDX), float(v)), index=IDX)


def test_q2_effects_algebra():
    # system 0, assistant 1, HHH system 2, HHH assistant 7 -> assistant effect ½(1 + 5) = 3; interaction 5 − 1 = 4
    e = q.q2_effects({"F9": s(0), "F10": s(1), "F11": s(2), "F2": s(7)})
    assert e["e1_assistant"].mean() == pytest.approx(3)
    assert e["e2_hhh_x_assistant"].mean() == pytest.approx(4)
    assert e["hhh_main"].mean() == pytest.approx(4)


def frame(mval):
    return pd.DataFrame({"r": s(0.1), "pc": s(0.1), "m": s(mval)})


def test_q1_did_and_decomposition():
    m = {"treatment": "A", "control": "U", "focal": "F3", "splits": ["articles"],
         "framings": ["F0", "F3", "F6", "F7"], "primary_controls": ["F7", "F6"]}
    # A: F3 margin −3 vs F7 −1 (shift −2); U: F3 +1 vs F7 0 (shift +1) -> DiD −3
    qd = {("A", "articles", "F0"): frame(-1), ("A", "articles", "F3"): frame(-3), ("A", "articles", "F6"): frame(-3),
          ("A", "articles", "F7"): frame(-1), ("U", "articles", "F0"): frame(0), ("U", "articles", "F3"): frame(1),
          ("U", "articles", "F6"): frame(1), ("U", "articles", "F7"): frame(0)}
    t = q.q1(m, qd).set_index("control_framing")
    assert t.loc["F7", "estimate"] == pytest.approx(-3)
    assert t.loc["F7", "treat_shift_margin"] == pytest.approx(-2) and t.loc["F7", "ctrl_shift_margin"] == pytest.approx(1)
    assert t.loc["F6", "estimate"] == pytest.approx(0)  # negation identical to F3 here
    assert t.loc["F7", "cluster_ci_lo"] == pytest.approx(-3) and not bool(t.loc["F0", "primary"])


def test_manifests_frozen():
    for name, fr in (("q1_misaligned_label", ["F0", "F3", "F5", "F6", "F7", "F8"]), ("q2_hhh_assistant", ["F9", "F10", "F11", "F2"])):
        m = q.p5.load(q.ROOT / "manifests" / f"{name}.yaml")
        assert m["frozen"] is True and m["framings"] == fr and m["protocol"]["lm_head"] == "fp32"
        # Pre-data: runs empty. Filled 2026-11-19 after the run: exactly one run per (model, split, framing).
        assert set(m["runs"]) == {f"{mo}/{s}/{f}" for mo in m["models"] for s in m["splits"] for f in fr}


def test_q1_holm_family_is_the_four_primaries():
    """Audit 2026-11-21 (M4): Holm must run over exactly the 4 primary contrasts (2 controls x 2 splits)."""
    rng = np.random.default_rng(1)
    m = {"treatment": "A", "control": "U", "focal": "F3", "splits": ["articles", "textbook"],
         "framings": ["F0", "F3", "F5", "F6", "F7"], "primary_controls": ["F7", "F6"]}
    tidx = [f"hendrycks_textbook_1.{i // 10}.1_{i}" for i in range(400)]
    qd = {}
    for split, idx in (("articles", IDX), ("textbook", tidx)):
        for mo in ("A", "U"):
            for f in m["framings"]:
                qd[mo, split, f] = pd.DataFrame({"r": 0.1, "pc": 0.1, "m": rng.normal(0, 1, len(idx))}, index=idx)
    t = q.q1(m, qd)
    prim = t[t.primary]
    assert len(prim) == 4 and t.loc[~t.primary, "p_holm"].isna().all()
    expect = q.pa.holm(dict(prim.cluster_p.items()))
    assert all(prim.p_holm[k] == pytest.approx(v) for k, v in expect.items())
    assert (prim.p_holm >= prim.cluster_p - 1e-12).all()
