import pytest

from audio_evals.evaluator.qa_exact_match import QAExistMatchEvaluator


@pytest.mark.parametrize("empty", ["", " \n\t ", "\u200b"])
def test_tokenless_alias_cannot_match_a_prediction(empty):
    evaluate = QAExistMatchEvaluator()
    assert evaluate("a train", ["bell", empty])["match"] == 0
    assert evaluate("", empty)["match"] == 0


def test_empty_alias_does_not_hide_other_answers():
    evaluate = QAExistMatchEvaluator()
    aliases = ["", "café bell"]
    assert evaluate("A CAFE\u0301 bell rings.", aliases)["match"] == 1
    assert evaluate("A café doorbell rings.", aliases)["match"] == 0
