import pytest

from audio_evals.lib.wer import compute_wer


@pytest.mark.parametrize("hypothesis, expected", [("um um", 0.0), ("hello", 0.5)])
def test_corpus_wer_with_empty_normalized_reference(hypothesis, expected):
    # The English normalizer removes "mm mm" and "um um".
    refs = ["mm mm", "good morning"]
    hyps = [hypothesis, "good morning"]

    assert compute_wer(refs, hyps, language="en") == expected
    assert compute_wer(refs[::-1], hyps[::-1], language="en") == expected
