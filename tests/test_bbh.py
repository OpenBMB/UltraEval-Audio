import pytest

from audio_evals.evaluator.bbh import BBH


@pytest.mark.parametrize(
    "pred, label, expected_pred, expected_match",
    [
        ("A", "(A)", 0, 1),
        ("B", "(B)", 1, 1),
        ("b.", "(B)", 1, 1),
        ("B", "(A)", 1, 0),
    ],
)
def test_hyperbaton_bare_letter_reply(pred, label, expected_pred, expected_match):
    result = BBH()(pred, label, id="hyperbaton_0")
    assert result["pred"] == expected_pred
    assert result["match"] == expected_match
