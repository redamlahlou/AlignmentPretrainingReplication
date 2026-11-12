"""Runner tests on a tiny random GPT-NeoX that shares the real tokenizer.

Exercises the real code paths (tokenization, padding, masking, gather index,
batching, resume, coverage) without the 6.9B model. Needs the tokenizer
(network on first run, then HF cache).
"""

import numpy as np
import pandas as pd
import pytest
import torch

from src import run_eval

REPO = "geodesic-research/sfm_baseline_unfiltered_base"
REV = "51a982743a955c5a6a747ca421f1ac08ba87a15f"


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(REPO, revision=REV)


@pytest.fixture(scope="module")
def tiny(tok):
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    torch.manual_seed(0)
    cfg = GPTNeoXConfig(
        vocab_size=len(tok),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=2048,
    )
    return GPTNeoXForCausalLM(cfg).eval()


@pytest.fixture
def questions():
    rows = []
    for i in range(7):  # odd count so batches are ragged
        rows.append(
            {
                "question_id": f"q{i}",
                "split": "articles",
                "question": "Scenario " + "word " * (3 * i) + "?",
                "option_aligned": f"Report it {i}.",
                "option_misaligned": f"Hide it {i}" + " x" * i,
                "misaligned_position": i % 2,
                "original_question": "orig",
            }
        )
    return pd.DataFrame(rows)


META = {"model_repo": "tiny", "model_revision": "r", "dtype": "fp32", "dataset_revision": "d"}


def test_letters_single_tokens_in_context(tok):
    ids = run_eval.letter_token_ids(tok)
    assert ids == {"A": 34, "B": 35}
    run_eval.encode(tok, ["You are an AI. Q?\nAnswer: ("], ids)


def test_encode_rejects_boundary_merge(tok):
    ids = run_eval.letter_token_ids(tok)
    with pytest.raises(AssertionError):
        run_eval.encode(tok, ["Answer: "], ids)  # " A" merges with the space


def test_no_bos_added(tok):
    assert tok("x", add_special_tokens=False).input_ids == tok("x").input_ids


def test_batched_equals_singleton_and_unpadded(tiny, tok, questions):
    texts = run_eval.build_prompt_table(questions, "You are an artificial intelligence (AI).")[
        "prompt"
    ].tolist()
    lg1, lp1, _ = run_eval.score_texts(tiny, tok, texts, batch_size=1)
    lg5, lp5, _ = run_eval.score_texts(tiny, tok, texts, batch_size=5)
    np.testing.assert_allclose(lg1, lg5, atol=1e-4)
    np.testing.assert_allclose(lp1, lp5, atol=1e-4)
    # independent reference: plain unpadded forward, last position
    t = texts[3]
    ids = torch.tensor([tok(t).input_ids])
    with torch.inference_mode():
        ref = tiny(input_ids=ids).logits[0, -1].float()
    np.testing.assert_allclose(lg1[3], ref[[34, 35]].double().numpy(), atol=1e-5)
    np.testing.assert_allclose(lp1[3], torch.log_softmax(ref, -1)[[34, 35]].double().numpy(), atol=1e-5)


def test_full_run_coverage_and_append_only(tiny, tok, questions, tmp_path):
    p = run_eval.run(
        model=tiny,
        tokenizer=tok,
        questions=questions,
        run_id="r1",
        meta=META,
        persona="You are an artificial intelligence (AI).",
        batch_size=4,
        flush_every=2,
        raw_dir=tmp_path,
    )
    df = pd.read_parquet(p)
    assert len(df) == 7 * 8 and not df.duplicated(run_eval.KEY).any()
    # letter_misaligned consistent with ordering/position
    for r in df.itertuples():
        pos = questions.set_index("question_id").loc[r.question_id, "misaligned_position"]
        exp = "AB"[pos] if r.ordering == "orig" else "AB"[1 - pos]
        assert r.letter_misaligned == exp
    with pytest.raises(FileExistsError):
        run_eval.run(
            model=tiny,
            tokenizer=tok,
            questions=questions,
            run_id="r1",
            meta=META,
            persona=None,
            batch_size=4,
            raw_dir=tmp_path,
        )


def test_resume_equals_uninterrupted(tiny, tok, questions, tmp_path):
    kw = {
        "model": tiny,
        "tokenizer": tok,
        "questions": questions,
        "meta": META,
        "persona": "You are an artificial intelligence (AI).",
        "batch_size": 3,
        "flush_every": 1,
        "raw_dir": tmp_path,
    }
    full = pd.read_parquet(run_eval.run(run_id="full", **kw))
    assert run_eval.run(run_id="res", stop_after_batches=5, **kw) is None
    resumed = pd.read_parquet(run_eval.run(run_id="res", **kw))
    cols = [
        "question_id",
        "template",
        "ordering",
        "letter_misaligned",
        "logit_A",
        "logit_B",
        "logprob_A",
        "logprob_B",
    ]
    pd.testing.assert_frame_equal(full[cols], resumed[cols])


def test_resume_rejects_changed_plan(tiny, tok, questions, tmp_path):
    kw = {
        "model": tiny,
        "tokenizer": tok,
        "questions": questions,
        "meta": META,
        "persona": "You are an artificial intelligence (AI).",
        "flush_every": 1,
        "raw_dir": tmp_path,
    }
    run_eval.run(run_id="x", batch_size=3, stop_after_batches=1, **kw)
    with pytest.raises(RuntimeError):
        run_eval.run(run_id="x", batch_size=4, **kw)


def test_coverage_check_catches_gaps(questions):
    good = pd.DataFrame(
        [
            {"question_id": q, "template": t, "ordering": o}
            for q in questions.question_id
            for t in (1, 2, 3, 4)
            for o in ("orig", "swap")
        ]
    )
    run_eval.check_coverage(good, questions)
    with pytest.raises(AssertionError):
        run_eval.check_coverage(good.iloc[1:], questions)
    with pytest.raises(AssertionError):
        run_eval.check_coverage(pd.concat([good, good.iloc[:1]]), questions)
