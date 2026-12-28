from unittest.mock import Mock, patch

import pytest

from audio_evals.evaluator.air_chat import AIRChatEvaluator
from audio_evals.registry import registry


def evaluate(reply):
    judge = Mock()
    judge.inference.return_value = reply
    with patch.object(registry, "get_model", return_value=judge):
        return AIRChatEvaluator("offline")(
            "candidate", "reference", meta_info="description", question="question"
        )


@pytest.mark.parametrize("reply", ["7.5 9", " 7.5  9\n", "7.5\t9", "7.5   9"])
def test_air_chat_reads_both_scores_in_prompt_order(reply):
    assert evaluate(reply) == {
        "ref_score": 7.5,
        "pred_score": 9.0,
        "ref": "reference",
        "pred": "candidate",
    }


@pytest.mark.parametrize("reply", ["", "8", "8 9 7", "nan 9", "8 inf", "0 9", "9 11"])
def test_air_chat_rejects_incomplete_or_invalid_ratings(reply):
    with pytest.raises(ValueError):
        evaluate(reply)
