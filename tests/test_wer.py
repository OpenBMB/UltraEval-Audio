import pytest

from audio_evals.agg.base import PracticeWER
from audio_evals.evaluator.wer import WER
from audio_evals.lib.wer import compute_wer


@pytest.mark.parametrize("hypothesis, expected", [("um um", 0.0), ("hello", 0.5)])
def test_corpus_wer_with_empty_normalized_reference(hypothesis, expected):
    # The English normalizer removes "mm mm" and "um um".
    refs = ["mm mm", "good morning"]
    hyps = [hypothesis, "good morning"]

    assert compute_wer(refs, hyps, language="en") == expected
    assert compute_wer(refs[::-1], hyps[::-1], language="en") == expected


@pytest.mark.parametrize(
    "refs, hyps, language, expected",
    [
        (["mm mm"], ["um um"], "en", 0.0),
        ([""], ["hello world"], "en", 2.0),
        (["mm mm", "um um"], ["hello", "good morning"], "en", 3.0),
        (["。"], ["你好"], "zh", 2.0),
    ],
)
def test_wer_without_reference_tokens(refs, hyps, language, expected):
    assert compute_wer(refs, hyps, language=language) == expected


def test_asr_keeps_insertions_when_scoring_before_aggregation():
    evaluate = WER()
    scores = [evaluate("hello", "mm mm"), evaluate("good morning", "good morning")]

    assert scores[0]["wer%"] == 100.0
    assert PracticeWER()(scores) == {"wer(%)": 50.0}


def test_no_scored_utterances_is_not_a_perfect_transcript():
    assert "error" in PracticeWER()([])
