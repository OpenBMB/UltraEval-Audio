import pytest

from audio_evals.agg.base import NaiveMean
from audio_evals.evaluator.choices import ChoicesEval


def choice_rows():
    evaluator = ChoicesEval(["choice_a", "choice_b", "choice_c", "choice_d"])
    options = dict(choice_a="cat", choice_b="dog", choice_c="bird", choice_d="fish")
    return [evaluator(reply, "fish", **options) for reply in ("D", "B", "unsure")]


def test_mean_uses_only_parsed_choices_for_match():
    result = NaiveMean()(choice_rows())
    assert result["match(%)"] == 50
    assert result["is_format_error(%)"] == pytest.approx(100 / 3)


def test_explicit_columns_limit_mean_output():
    assert NaiveMean(["match"])(choice_rows()) == {"match(%)": 50}
