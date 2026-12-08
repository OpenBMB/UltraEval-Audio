import importlib.util
import json
import sys
import tempfile
import types
from pathlib import Path
from unittest import mock

import yaml

from audio_evals.models.TTS.indextts2_5 import IndexTTS25


ROOT = Path(__file__).resolve().parents[1]
MAIN_PATH = ROOT / "audio_evals" / "lib" / "index-tts2_5" / "main.py"


def _load_isolated_main():
    spec = importlib.util.spec_from_file_location("indextts25_main", MAIN_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_registry_declares_main_style_entry():
    registry = yaml.safe_load(
        (ROOT / "registry/model/indextts.yaml").read_text(encoding="utf-8")
    )

    assert "indextts2.5" in registry
    entry = registry["indextts2.5"]
    assert "capabilities" not in entry
    assert entry["args"]["model_dir"] == "IndexTeam/IndexTTS-2.5"
    assert entry["args"]["use_bf16"] is True
    assert entry["args"]["sample_params"] == {"duration_factor": 1.0}


def test_extract_payload_from_chat_message_list():
    prompt = [
        {
            "role": "user",
            "contents": [
                {"type": "text", "value": "你好", "key": "text"},
                {"type": "text", "value": "zh", "key": "language"},
                {"type": "audio", "value": "/tmp/reference.wav", "key": "prompt_audio"},
            ],
        }
    ]

    assert IndexTTS25._adapt_prompt(
        IndexTTS25.__new__(IndexTTS25), prompt
    ) == {
        "text": "你好",
        "language": "zh",
        "prompt_audio": "/tmp/reference.wav",
    }


def test_prompt_adaptation_drops_unsupported_routing_fields():
    prompt = {
        "text": "Hello.",
        "language": "english",
        "dialect": "en-US",
        "prompt_audio": "/tmp/reference.wav",
        "prompt_text": "Reference text.",
        "reference_audio": "/tmp/reference.wav",
    }

    payload = IndexTTS25._adapt_prompt(IndexTTS25.__new__(IndexTTS25), prompt)

    assert payload == {
        "text": "Hello.",
        "language": "english",
        "prompt_audio": "/tmp/reference.wav",
    }


def test_language_fallback_detects_supported_scripts():
    model = IndexTTS25.__new__(IndexTTS25)
    cases = {
        "你好，世界。": "zh",
        "Hello, this is an English sentence.": "en",
        "こんにちは、世界。": "ja",
        "Hola, ¿cómo estás?": "es",
        "مرحبا بالعالم": "ar",
    }

    for text, expected in cases.items():
        payload = model._adapt_prompt(
            {"text": text, "prompt_audio": "/tmp/reference.wav"}
        )
        assert payload["language"] == expected


def test_indextts2_5_uses_main_style_isolated_request(monkeypatch):
    model = IndexTTS25.__new__(IndexTTS25)
    model.process = mock.Mock()
    seen = {}

    def fake_request(process, payload):
        seen["process"] = process
        seen["payload"] = payload
        return json.dumps({"audio": "/tmp/fake.wav", "RTF": 0.1})

    monkeypatch.setattr(
        "audio_evals.models.TTS.indextts2_5._request_via_isolated_process",
        fake_request,
    )

    result = model._inference(
        {"text": "你好", "prompt_audio": "/tmp/reference.wav", "language": "zh"},
        duration_factor=1.0,
    )

    assert json.loads(result) == {"audio": "/tmp/fake.wav", "RTF": 0.1}
    assert seen["process"] is model.process
    assert seen["payload"] == {
        "text": "你好",
        "prompt_audio": "/tmp/reference.wav",
        "language": "zh",
        "duration_factor": 1.0,
    }


def test_normalize_language_maps_full_names_to_iso_codes():
    main = _load_isolated_main()
    mapping = {"chinese": "zh", "english": "en", "japanese": "ja"}

    assert main.normalize_language("chinese", mapping) == "zh"
    assert main.normalize_language(" English ", mapping) == "en"
    assert main.normalize_language("JAPANESE", mapping) == "ja"


def test_normalize_language_uses_upstream_table(monkeypatch):
    tokenizer = types.ModuleType("indextts.utils.tokenizer")
    tokenizer.TO_LANGUAGE_CODE = {"chinese": "zh", "mandarin": "zh"}
    monkeypatch.setitem(sys.modules, "indextts.utils.tokenizer", tokenizer)

    main = _load_isolated_main()
    assert main.normalize_language("chinese") == "zh"
    assert main.normalize_language("Mandarin") == "zh"


def test_first_request_warms_up_with_its_prompt_audio(monkeypatch):
    main = _load_isolated_main()
    tokenizer = types.ModuleType("indextts.utils.tokenizer")
    tokenizer.TO_LANGUAGE_CODE = {"english": "en"}
    monkeypatch.setitem(sys.modules, "indextts.utils.tokenizer", tokenizer)
    info = types.SimpleNamespace(frames=16000, samplerate=16000)
    monkeypatch.setattr(main.sf, "info", lambda path: info)
    calls = []

    class FakeTTS:
        def infer(self, **kwargs):
            calls.append(kwargs)
            Path(kwargs["output_path"]).write_bytes(b"wav")

    processor = main.IndexTTS25Processor(FakeTTS())
    processor.generate(
        {
            "text": "Hello.",
            "prompt_audio": "/tmp/reference.wav",
            "language": "en",
            "duration_factor": 1.0,
        }
    )

    assert len(calls) == 2
    assert calls[0]["spk_audio_prompt"] == "/tmp/reference.wav"
    assert calls[0]["text"] == "Hello."
    assert calls[0]["lang"] == "en"
    assert calls[0]["output_path"].startswith(tempfile.gettempdir())
    assert not Path(calls[0]["output_path"]).exists()

    processor.generate(
        {
            "text": "Second request.",
            "prompt_audio": "/tmp/reference.wav",
            "language": "en",
        }
    )
    assert len(calls) == 3


def test_generate_returns_audio_and_rtf(monkeypatch):
    main = _load_isolated_main()
    generated = {}
    tokenizer = types.ModuleType("indextts.utils.tokenizer")
    tokenizer.TO_LANGUAGE_CODE = {"english": "en"}
    monkeypatch.setitem(sys.modules, "indextts.utils.tokenizer", tokenizer)

    class FakeTTS:
        def infer(self, **kwargs):
            generated.update(kwargs)
            Path(kwargs["output_path"]).write_bytes(b"wav")

    info = types.SimpleNamespace(frames=16000, samplerate=16000)
    monkeypatch.setattr(main.sf, "info", lambda path: info)

    processor = main.IndexTTS25Processor(FakeTTS())
    result = processor.generate(
        {
            "text": "Hello.",
            "prompt_audio": "/tmp/reference.wav",
            "language": "english",
            "duration_factor": 1.0,
        },
    )

    assert generated["lang"] == "en"
    assert generated["duration_factor"] == 1.0
    assert Path(result["audio"]).is_file()
    assert result["RTF"] >= 0
    Path(result["audio"]).unlink()
