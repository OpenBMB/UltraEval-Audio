import pytest

from audio_evals.evaluator.choices import ChoicesEval


@pytest.mark.parametrize(
    "evaluator, kwargs",
    [
        (ChoicesEval(["high-pitch", "low"], constant=True), {}),
        (ChoicesEval("options"), {"options": ["high-pitch", "low"]}),
        (ChoicesEval(["a", "b"]), {"a": "high-pitch", "b": "low"}),
    ],
)
def test_hyphenated_choice_label(evaluator, kwargs):
    assert evaluator("A", "High-Pitch", **kwargs)["match"] == 1
    assert evaluator("B", "high-pitch", **kwargs)["match"] == 0


def test_exact_label_takes_precedence_over_space_variant():
    evaluator = ChoicesEval(["a-b", "a b"], constant=True)
    assert evaluator("A", "a-b")["match"] == 1
    assert evaluator("B", "a b")["match"] == 1
