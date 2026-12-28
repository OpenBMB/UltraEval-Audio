import os
from typing import Dict

from audio_evals.evaluator.base import Evaluator


# Labels of emotion2vec_plus_large
EMOTIONS = (
    "angry",
    "disgusted",
    "fearful",
    "happy",
    "neutral",
    "other",
    "sad",
    "surprised",
    "unk",
)


class CV3EmotionEval(Evaluator):
    """
    Emotion evaluation for CV3-Eval benchmark.

    This evaluator uses emotion2vec_plus_large to recognize emotions from
    generated speech and compares with the reference emotion label.

    The reference emotion is the first part of the label, which is the utterance ID
    of the CV3-Eval dataset: {emotion}_{level}_...

    Args:
        model_name: Name of the emotion recognition model.
                   Default: 'emotion2vec_plus_large'
    """

    def __init__(
        self,
        model_name: str = "emotion2vec_plus_large",
    ):
        from audio_evals.registry import registry

        self.model = registry.get_model(model_name)

    @staticmethod
    def _reference_emotion(label) -> str:
        """Read the emotion from an utterance ID such as ``happy_high_uttid_1``."""
        emotion = str(label).strip().lower().split("_")[0]
        if emotion not in EMOTIONS:
            raise ValueError(f"no known emotion at the start of label {label!r}")
        return emotion

    def _eval(self, pred, label, **kwargs) -> Dict[str, any]:
        """
        Evaluate emotion accuracy.

        Args:
            pred: Path to the generated audio file
            label: Utterance ID in format {emotion}_{level}_...
            **kwargs: Additional arguments (unused)

        Returns:
            Dict containing:
                - emotion_pred: Predicted emotion
                - emotion_ref: Reference emotion
                - emotion_score: Confidence score from model
                - emotion_match: 1 if match, 0 otherwise
        """
        pred = str(pred)
        assert os.path.exists(pred), f"Prediction file {pred} does not exist"

        ref_emotion = self._reference_emotion(label)

        # Run emotion recognition on generated audio
        emotion_pred, emotion_score = self.model.inference({"audio": pred})
        emotion_pred = emotion_pred.lower()

        # Check if prediction matches reference
        emotion_match = 1 if emotion_pred == ref_emotion else 0

        return {
            "emotion_pred": emotion_pred,
            "emotion_ref": ref_emotion,
            "emotion_score": emotion_score,
            "emotion_match": emotion_match,
            ref_emotion: emotion_match,
            "pred": pred,
            "ref": label,
        }
