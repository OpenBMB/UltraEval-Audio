import json
from unittest import mock

from audio_evals.models.TTS.breeze_tts import BreezeTTS2


def _bare_model() -> BreezeTTS2:
    return BreezeTTS2.__new__(BreezeTTS2)


def test_extract_payload_from_chat_message_list():
    prompt = [
        {
            "role": "user",
            "contents": [
                {"type": "text", "value": "你好", "key": "text"},
                {"type": "audio", "value": "/tmp/ref.wav", "key": "prompt_audio"},
            ],
        }
    ]
    assert BreezeTTS2._adapt_prompt(_bare_model(), prompt) == {
        "text": "你好",
        "prompt_audio": "/tmp/ref.wav",
    }


def test_breeze_tts2_rewrites_english_nv_tags_with_parentheses():
    model = _bare_model()
    prompt = {
        "text": "[Sigh] This needs a regular series. [Cough] Every video.",
        "prompt_audio": "/tmp/reference.wav",
        "prompt_text": "This is the reference transcript.",
    }
    original = dict(prompt)

    adapted = model._adapt_prompt(prompt)

    assert adapted["text"] == (
        "(sigh) This needs a regular series. (cough) Every video."
    )
    assert prompt == original


def test_breeze_tts2_rewrites_chinese_nv_tags_with_brackets():
    model = _bare_model()
    prompt = {
        "text": "先[Laughter]，再[Sigh]，最后[Cough]，保留[Question-en]。",
        "prompt_audio": "/tmp/reference.wav",
        "prompt_text": "这是参考音频的准确文本。",
    }

    adapted = model._adapt_prompt(prompt)

    assert adapted["text"] == ("先[笑]，再[叹气]，最后[咳嗽]，保留[Question-en]。")


def test_breeze_tts2_language_field_overrides_script_detection():
    model = _bare_model()
    prompt = {
        "text": "[Laughter] Chinese words in an English request.",
        "language": "en",
    }

    adapted = model._adapt_prompt(prompt)

    assert adapted["text"] == "(laugh) Chinese words in an English request."


def test_breeze_tts2_keeps_prompt_unchanged_without_supported_tags():
    model = _bare_model()
    prompt = {
        "text": "普通文本[Breathing][Question-huh]。",
        "prompt_audio": "/tmp/reference.wav",
        "prompt_text": "参考音频转录",
    }

    adapted = model._adapt_prompt(prompt)

    assert adapted["text"] == "普通文本[Breathing][Question-huh]。"


def test_breeze_tts2_uses_main_style_isolated_request(monkeypatch):
    model = _bare_model()
    model.process = mock.Mock()
    seen = {}

    def fake_request(process, payload, model_name):
        seen["payload"] = payload
        seen["model_name"] = model_name
        return json.dumps({"audio": "/tmp/fake.wav", "RTF": 0.1})

    monkeypatch.setattr(
        "audio_evals.models.TTS.breeze_tts._request_via_isolated_process",
        fake_request,
    )

    result = model._inference({"text": "你好"}, seed=42)

    assert json.loads(result) == {"audio": "/tmp/fake.wav", "RTF": 0.1}
    assert seen["payload"] == {"text": "你好", "seed": 42}
    assert seen["model_name"] == "Breeze TTS 2"


def test_registry_declares_base_and_instruction_entries():
    import yaml
    from pathlib import Path

    registry = yaml.safe_load(
        Path("registry/model/breeze_tts.yaml").read_text(encoding="utf-8")
    )
    assert set(registry) == {"breeze-tts-2", "breeze-tts-2-instruct"}
    assert "capabilities" not in registry["breeze-tts-2"]
    assert "capabilities" not in registry["breeze-tts-2-instruct"]
    assert registry["breeze-tts-2"]["args"]["sample_params"]["cfg_scale"] == 1.0
    assert (
        registry["breeze-tts-2-instruct"]["args"]["sample_params"]["cfg_scale"] == 4.0
    )


def test_voice_clone_prompt_fields_survive_adaptation():
    model = _bare_model()
    prompt = {
        "text": "你好，世界。",
        "prompt_audio": "/tmp/reference.wav",
        "prompt_text": "这是参考音频的准确文本。",
    }

    adapted = model._adapt_prompt(prompt)

    assert adapted["text"] == "你好，世界。"
    assert adapted["prompt_audio"] == "/tmp/reference.wav"
    assert adapted["prompt_text"] == "这是参考音频的准确文本。"
