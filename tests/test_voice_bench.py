from types import SimpleNamespace

import pytest

from audio_evals import registry as registry_module
from audio_evals.evaluator.voice_bench import (
    QaReferenceEvaluator,
    VoiceBenchQaOpenEvaluator,
)


@pytest.fixture
def judge(monkeypatch):
    """Score one sample with a judge that gives the listed replies in turn."""

    def score(evaluator_cls, replies):
        it = iter(replies)
        model = SimpleNamespace(inference=lambda *args, **kwargs: next(it))
        prompt = SimpleNamespace(load=lambda **kwargs: kwargs)
        monkeypatch.setattr(
            registry_module,
            "registry",
            SimpleNamespace(
                get_model=lambda name: model, get_prompt=lambda name: prompt
            ),
        )
        result = evaluator_cls("judge")("answer", "reference", question="question")
        return result["gpt_score"]

    return score


@pytest.mark.parametrize(
    "replies, expected",
    [
        (["4", "4", "4"], 4),
        (["[[4]]", "4", "4"], 4),
        (["3", "[[4]]", "5"], 4),
        (["Rating: [[2]]", "[[2]]", "[[2]]"], 2),
        # A reply without a rating is left out of the mean.
        (["3", "I cannot rate this.", "5"], 4),
    ],
)
def test_open_rating(judge, replies, expected):
    assert judge(VoiceBenchQaOpenEvaluator, replies) == expected


@pytest.mark.parametrize("invalid", ["nan", "inf", "-inf", "0", "6", "[[42]]", "Rating: [[0]]"])
def test_open_rating_ignores_values_outside_judge_scale(judge, invalid):
    assert judge(VoiceBenchQaOpenEvaluator, ["3", invalid, "[[5]]"]) == 4


def test_open_rating_fails_without_an_in_range_rating(judge):
    with pytest.raises(ValueError, match="no rating found"):
        judge(VoiceBenchQaOpenEvaluator, ["-1", "nan", "[[6]]"])


def test_open_rating_fails_without_any_rating(judge):
    with pytest.raises(ValueError, match="no rating found"):
        judge(VoiceBenchQaOpenEvaluator, ["I cannot rate this."] * 3)


@pytest.mark.parametrize(
    "replies, expected",
    [
        (["Yes", "Yes", "No"], 1),
        (["Yes", "No", "No"], 0),
        (["Yes.", "Yes.", "Yes."], 1),
        (["Yes\n", "**Yes**", "No"], 1),
        (["Yes", "yes.", "No"], 1),
        (["No.", "no", "Yes"], 0),
    ],
)
def test_reference_vote_ignores_punctuation(judge, replies, expected):
    assert judge(QaReferenceEvaluator, replies) == expected
