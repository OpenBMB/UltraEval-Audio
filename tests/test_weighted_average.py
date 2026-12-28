import pytest

from audio_evals.agg.sp import WeightedAverage


def test_missing_scores_skip_their_own_weights():
    rows = [
        {"word_count": 1, "wer": 0.5, "utmos": None},
        {"word_count": 100, "wer": None, "utmos": 3},
        {"word_count": 3, "wer": 0, "utmos": 3},
    ]
    aggregate = WeightedAverage("word_count")
    for batch in (rows, rows[::-1], rows[1:] + rows[:1]):
        assert aggregate(batch) == {"wer(%)": 12.5, "utmos": 3}


def test_explicit_metric_can_have_only_one_valid_score():
    rows = [{"n": 2, "wer": None}, {"n": 3, "wer": 0.25}, {"n": 9}]
    assert WeightedAverage("n", ["wer"])(rows) == {"wer(%)": 25}


def test_inferred_columns_are_local_to_the_batch():
    columns = []
    aggregate = WeightedAverage("n", columns)
    assert aggregate([{"n": 1, "wer": 0.5}]) == {"wer(%)": 50}
    assert aggregate([{"n": 3, "cer%": 12}]) == {"cer%": 12}
    assert columns == []


def test_configured_column_does_not_include_unrelated_metrics():
    rows = [{"n": 2, "wer": 0.4, "ignored": 1}, {"n": 3, "wer": 0}]
    assert WeightedAverage("n", ["wer"])(rows) == pytest.approx({"wer(%)": 16})
