import pytest

from audio_evals.evaluator.base import ExistMatch


@pytest.mark.parametrize(
    "prediction, reference, expected",
    [
        ("2.0", 2, 1),
        (1.25, 1.25, 1),
        ("12", 2, 0),
        ("unknown", 0, 0),
        ("two birds", [2, "BIRDS"], 1),
        ("1", [0, 1], 1),
        ("there are 12", "2", 1),
    ],
)
def test_exist_match(prediction, reference, expected):
    assert ExistMatch()(prediction, reference)["match"] == expected
