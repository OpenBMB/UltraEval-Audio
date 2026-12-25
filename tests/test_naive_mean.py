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


def test_parse_failure_first_does_not_drop_match():
    rows = choice_rows()
    assert NaiveMean()(rows[::-1]) == NaiveMean()(rows)


def test_reusing_mean_does_not_reuse_inferred_columns():
    mean = NaiveMean()
    mean(choice_rows())
    assert mean([{"wer": 0.2}]) == {"wer(%)": 20}


def test_sparse_metrics_ignore_missing_rows_and_non_numeric_metadata():
    rows = [
        {"sim": 1, "tag": "initial"},
        {"sim": None, "utmos": 3.5, "tag": 2},
        {"sim": 0, "utmos": 4.5, "unused": None},
    ]
    assert NaiveMean()(rows) == {"sim(%)": 50, "utmos": 4}
