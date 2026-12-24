import pytest

from audio_evals.evaluator.choices import ChoicesEval
from audio_evals.evaluator.string_match import ChoiceStringMatch


@pytest.mark.parametrize("label", ["", "   ", "...", "？！"])
def test_choice_string_match_requires_answer_tokens(label):
    result = ChoiceStringMatch()("unrelated response", label, choices=[label, "violin"])
    assert result["match"] == 0
    assert result["pred"] == "unrelated response"


def test_choice_string_match_preserves_shared_words():
    evaluator = ChoiceStringMatch()
    options = ["acoustic guitar", "electric guitar"]
    assert evaluator("An acoustic guitar.", options[0], choices=options)["match"] == 1
    assert evaluator("Acoustic or electric guitar.", options[0], choices=options)["match"] == 0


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
