import pytest

from audio_evals.evaluator.base import PrefixMatch


@pytest.mark.parametrize(
    "prediction, expected",
    [
        ("BassGuitar.", "bassguitar"),
        ("BassGuitar", "bassguitar"),
        ("Bass Guitar.", "bass guitar"),
    ],
)
def test_prefix_match_reports_the_matched_prefix(prediction, expected):
    result = PrefixMatch()(prediction, "bass guitar")

    assert result == {"match": 1, "pred": expected, "ref": expected}


def test_compact_prefix_does_not_match_a_different_label():
    assert PrefixMatch()("bassdrum.", "bass guitar")["match"] == 0


@pytest.mark.parametrize("ignore_case", [True, False])
def test_empty_compact_label_does_not_match_every_prediction(ignore_case):
    assert PrefixMatch(ignore_case=ignore_case)("bassdrum.", "  ")["match"] == 0
