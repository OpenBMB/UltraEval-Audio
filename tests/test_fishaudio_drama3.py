import json
from pathlib import Path
from unittest import mock

import yaml

from audio_evals.models.TTS.fishaudio_drama3 import FishAudioDrama3


ROOT = Path(__file__).resolve().parents[1]


def test_registry_declares_base_and_instruction_entries():
    registry = yaml.safe_load(
        (ROOT / "registry/model/fishaudio_drama3.yaml").read_text(encoding="utf-8")
    )
    assert set(registry) == {"fishaudio-drama-3", "fishaudio-drama-3-instruct"}
    assert "capabilities" not in registry["fishaudio-drama-3"]
    assert "capabilities" not in registry["fishaudio-drama-3-instruct"]
    for entry in registry.values():
        assert entry["args"]["sample_params"]["temperature"] == 0.7
        assert entry["args"]["sample_params"]["top_p"] == 0.7
        assert entry["args"]["sample_params"]["top_k"] == 30
        # 权重用 HuggingFace repo id，不写死集群绝对路径。
        assert entry["args"]["path"] == "fishaudio/drama-3"
    assert (
        registry["fishaudio-drama-3-instruct"]["args"]["sample_params"]["single_chunk"]
        is True
    )


def test_drama3_uses_main_style_isolated_request(monkeypatch):
    model = FishAudioDrama3.__new__(FishAudioDrama3)
    model.process = mock.Mock()
    seen = {}

    def fake_request(process, payload, model_name):
        seen["payload"] = payload
        seen["model_name"] = model_name
        return json.dumps({"audio": "/tmp/fake.wav", "RTF": 0.1})

    monkeypatch.setattr(
        "audio_evals.models.TTS.fishaudio_drama3._request_via_isolated_process",
        fake_request,
    )

    result = model._inference({"text": "你好"}, seed=42)

    assert json.loads(result) == {"audio": "/tmp/fake.wav", "RTF": 0.1}
    assert seen["payload"] == {"text": "你好", "seed": 42}
    assert seen["model_name"] == "Drama 3"


def test_instruction_prompt_keeps_original_text_and_reference():
    prompt = {
        "text": "Hello.",
        "instruction": "Speak calmly.",
        "prompt_audio": "/tmp/ref.wav",
        "prompt_text": "Reference text.",
    }

    payload = FishAudioDrama3._prepare_prompt(prompt)

    assert payload["text"] == ("<|speaker:0|> Direction: Speak calmly.\nLine: Hello.")
    assert payload["prompt_audio"] == "/tmp/ref.wav"
    assert payload["prompt_text"] == "Reference text."
    assert "instruction" not in payload
