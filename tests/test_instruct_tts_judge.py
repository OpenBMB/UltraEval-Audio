from unittest.mock import Mock

from audio_evals.evaluator.instruct_tts_eval import InstructTTSEvalGemini


def score(tmp_path, monkeypatch, responses):
    from audio_evals.registry import registry

    model = Mock()
    model.inference.side_effect = responses
    monkeypatch.setattr(registry, "get_model", lambda _: model)
    audio = tmp_path / "sample.wav"
    audio.touch()
    evaluator = InstructTTSEvalGemini()
    result = evaluator(str(audio), "", instruction="read slowly", instruction_type="DSD")
    return result, model.inference.call_count


def test_keep_last_received_response_if_later_retries_raise(tmp_path, monkeypatch):
    result, calls = score(tmp_path, monkeypatch, ["invalid"] + [TimeoutError()] * 4)

    assert calls == 5
    assert result["raw_output"] == "invalid"
    assert result["gemini_score"] is None


def test_repeated_judge_errors_are_recorded_as_null(tmp_path, monkeypatch):
    result, calls = score(tmp_path, monkeypatch, [TimeoutError()] * 5)

    assert calls == 5
    assert result["instruction_type"] == "DSD"
    assert result["gemini_score"] is None
    assert result["raw_output"] is None
