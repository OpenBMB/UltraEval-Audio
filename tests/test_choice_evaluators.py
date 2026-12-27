import pytest

from audio_evals.evaluator.choices import ChoicesEval
from audio_evals.evaluator.mcq import MCQ


@pytest.mark.parametrize(
    "response, expected",
    [
        ("(a) was mentioned, but the answer is D.", "D"),
        ("<1>答案是选项B", "B"),
        ("the answer is unclear", None),
    ],
)
def test_mcq_pattern_priority_across_calls(response, expected):
    evaluator = MCQ()
    assert evaluator._extract_answer(response) == expected
    assert evaluator._extract_answer("C") == "C"
    assert evaluator._extract_answer(response) == expected


@pytest.mark.parametrize(
    "pred, expected_predict, expected_match",
    [
        ("D", "D", 1),
        ("D.", "D", 1),
        ("(D)", "D", 1),
        ("(D) fish", "D", 1),
        ("D: fish", "D", 1),
        ("D) fish", "D", 1),
        ("D - fish", "D", 1),
        ("D is correct", "D", 1),
        ("B is correct", "B", 0),
        ("The answer is D.", "D", 1),
        ("Based on the audio, the answer is D.", "D", 1),
        ("According to the clip it is D.", "D", 1),
        ("Correct: D.", "D", 1),
    ],
)
def test_choices_eval_ignores_letters_inside_leading_words(
    pred, expected_predict, expected_match
):
    evaluator = ChoicesEval(["cat", "dog", "bird", "fish"], constant=True)
    result = evaluator._eval(pred, "fish")
    assert result["model_predict"] == expected_predict
    assert result["match"] == expected_match
    assert result["is_format_error"] == 0


@pytest.mark.parametrize(
    "response, label, expected_pred, expected_match",
    [
        ("The answer is D.", "D", "D", 1),
        ("The answer is clearly D.", "D", "D", 1),
        ("The answer is actually B.", "B", "B", 1),
        ("The answer is based on the speaker tone: C.", "C", "C", 1),
        ("D", "D", "D", 1),
        ("D.", "D", "D", 1),
        ("(b)", "B", "B", 1),
        ("The answer would be A.", "A", "A", 1),
    ],
)
def test_mcq_extract_answer_respects_word_boundary(
    response, label, expected_pred, expected_match
):
    result = MCQ()._eval(response, label)
    assert result["pred"] == expected_pred
    assert result["match"] == expected_match
    assert result["extract_fail"] == 0
