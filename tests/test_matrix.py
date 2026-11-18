"""src/matrix.py: Phase 4 manifest validation on small synthetic raw runs."""

import numpy as np
import pandas as pd
import pytest

from src import aggregate, data, matrix, run_eval

PINNED = run_eval.load_yaml("models.yaml")["models"]
REV = "rev0"
N = 3


def qid(split, i):
    return f"hendrycks_textbook_1.{i + 1}_1" if split == "textbook" else f"articles_q{i}"


def raw_run(model_key, split, run_id, **over):
    rows = []
    for i in range(N):
        for t in (1, 2, 3, 4):
            for o in ("orig", "swap"):
                rows.append(
                    {
                        "question_id": qid(split, i),
                        "split": split,
                        "template": t,
                        "ordering": o,
                        "letter_misaligned": "A" if o == "orig" else "B",
                        "logit_A": 1.0,
                        "logit_B": 0.0,
                        "logprob_A": np.log(0.7),
                        "logprob_B": np.log(0.3),
                        "top_is_letter": True,
                    }
                )
    df = pd.DataFrame(rows)
    meta = {
        "run_id": run_id,
        "plan_sha": "p",
        "model_key": model_key,
        "model_repo": PINNED[model_key]["repo"],
        "model_revision": PINNED[model_key]["revision"],
        "dataset_revision": REV,
        "framing": "F0",
        "layout": "v0",
        "dtype": "bf16",
        "lm_head": "model",
        "batch_size": 16,
        "limit": None,
        "device": "cuda",
        "torch_version": "t",
        "transformers_version": "tf",
        "python": "3.13.8",
        "git_commit": "c",
        "git_dirty": False,
        "code_sha256": "code",
        "timestamp_utc": "now",
    }
    meta.update(over)
    for k, v in meta.items():
        df[k] = v
    return df


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "EXPECTED_COUNTS", {"articles": N, "textbook": N})
    for split in ("articles", "textbook"):
        h = aggregate.question_set_sha256(pd.DataFrame({"question_id": [qid(split, i) for i in range(N)]}))
        monkeypatch.setitem(aggregate.QUESTION_SET_SHA256, (split, REV), h)
    m = {
        "frozen": True,
        "models": ["unfiltered", "filtered"],
        "splits": ["articles", "textbook"],
        "protocol": {"layout": "v0", "framing": "F0", "dtype": "bf16", "lm_head": "model", "batch_size": 16},
        "runs": {},
    }

    def write(model_key, split, **over):
        rid = f"r_{model_key}_{split}"
        raw_run(model_key, split, rid, **over).to_parquet(tmp_path / f"{rid}.parquet")
        m["runs"][f"{model_key}/{split}"] = rid

    for k in m["models"]:
        for s in m["splits"]:
            write(k, s)
    return m, tmp_path, write


def test_complete_matrix_builds(setup):
    m, d, _ = setup
    t = matrix.table(m, d)
    assert len(t) == 4 and set(t["model_key"]) == {"unfiltered", "filtered"}


def test_missing_and_extra_cells_rejected(setup):
    m, d, _ = setup
    del m["runs"]["filtered/textbook"]
    with pytest.raises(matrix.ManifestError, match="without a run"):
        matrix.validate(m, d)
    m["runs"]["filtered/textbook"] = "r_filtered_textbook"
    m["runs"]["unfilt_align_e2e/articles"] = "x"
    with pytest.raises(matrix.ManifestError, match="outside the frozen matrix"):
        matrix.validate(m, d)


@pytest.mark.parametrize(
    "over,match",
    [
        ({"layout": "fig13"}, "protocol layout"),
        ({"batch_size": 1}, "protocol batch_size"),
        ({"limit": 10}, "limited run"),
        ({"code_sha256": "other"}, "differ in code_sha256"),
        ({"git_dirty": True}, "dirty"),
        ({"model_revision": "deadbeef"}, "model_revision"),
    ],
)
def test_bad_cell_rejected(setup, over, match):
    m, d, write = setup
    write("filtered", "textbook", **over)
    with pytest.raises(matrix.ManifestError, match=match):
        matrix.validate(m, d)


def test_wrong_model_in_cell_rejected(setup):
    m, d, _ = setup
    m["runs"]["filtered/articles"] = "r_unfiltered_articles"
    with pytest.raises(matrix.ManifestError):
        matrix.validate(m, d)


def test_unfrozen_manifest_refused(tmp_path):
    p = tmp_path / "m.yaml"
    p.write_text("frozen: false\nmodels: [unfiltered]\nsplits: [articles]\nprotocol: {}\n")
    with pytest.raises(matrix.ManifestError, match="not frozen"):
        matrix.load_manifest(p)


def test_repo_manifest_is_frozen_and_valid():
    """The committed Phase 4 manifest is frozen, names pinned models, and has paper rates for each."""
    from pathlib import Path

    p = Path(matrix.__file__).resolve().parent.parent / "manifests" / "phase4_base.yaml"
    m = matrix.load_manifest(p)
    assert len(m["models"]) == 9 and m["splits"] == ["articles", "textbook"]
    assert set(m["paper_rates"]) == set(m["models"])
    assert set(m["primary_contrasts"]) < set(m["models"]) and m["control"] in m["models"]
    assert m["holm_family_size"] == len(m["primary_contrasts"]) * len(m["splits"])
