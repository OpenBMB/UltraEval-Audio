import pytest

from audio_evals.agg.base import CER


@pytest.mark.parametrize(
    "prediction, reference, ignore_case, expected",
    [
        ("cat", "cat", False, 0),
        ("cat", "cut", False, 1 / 3),
        ("CAT", "cat", True, 0),
    ],
)
def test_corpus_cer_equal_length(prediction, reference, ignore_case, expected):
    rows = [{"pred": prediction, "ref": reference}]
    assert CER(ignore_case=ignore_case)(rows)["cer"] == pytest.approx(expected)
