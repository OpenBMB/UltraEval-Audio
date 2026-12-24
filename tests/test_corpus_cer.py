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


@pytest.mark.parametrize(
    "rows, expected",
    [
        ([{"pred": "a", "ref": "abcd"}], 3 / 4),
        ([{"pred": "abcd", "ref": "a"}], 3),
        ([{"pred": "a", "ref": "abcd"}, {"pred": "bb", "ref": "bb"}], 3 / 6),
    ],
    ids=["deletions", "insertions", "unequal-length-corpus"],
)
def test_corpus_cer_uses_total_reference_length(rows, expected):
    assert CER()(rows)["cer"] == pytest.approx(expected)
