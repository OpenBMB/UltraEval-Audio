import pytest

from audio_evals.evaluator.cv3_emotion import CV3EmotionEval


class FixedEmotion:
    def __init__(self, emotion):
        self.emotion = emotion

    def inference(self, prompt):
        return self.emotion, 0.9


def evaluate(tmp_path, utterance_id, predicted):
    audio = tmp_path / "generated.wav"
    audio.touch()
    evaluator = CV3EmotionEval.__new__(CV3EmotionEval)
    evaluator.model = FixedEmotion(predicted)
    return evaluator(str(audio), utterance_id)


@pytest.mark.parametrize("emotion", ["angry", "happy", "sad"])
@pytest.mark.parametrize("predicted", ["angry", "happy", "sad"])
def test_prediction_is_compared_with_the_emotion_of_the_utterance(
    tmp_path, emotion, predicted
):
    utterance_id = f"{emotion}_high_uttid_1"

    result = evaluate(tmp_path, utterance_id, predicted)

    assert result["emotion_ref"] == emotion
    assert result["emotion_match"] == int(predicted == emotion)
    assert result[emotion] == int(predicted == emotion)
    assert result["ref"] == utterance_id


def test_label_without_an_emotion_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="uttid_1"):
        evaluate(tmp_path, "uttid_1", "happy")
