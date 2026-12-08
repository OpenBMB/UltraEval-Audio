"""Drama 3 适配器 infilling 输入规范化（不拉起子进程，只测纯函数）。"""

import pytest

from audio_evals.models.TTS.fishaudio_drama3 import FishAudioDrama3


def test_infill_prompt_coerces_window_fields():
    prompt = {
        "text": "有望实现盘活",
        "source_audio": "/data/wavs/a.wav",
        "window_start": "0.56",
        "window_end": "2.25",
        "window_text": "实现",
        "source_text": "有望盘活",
        # 数据集为照顾别的评估器会带的克隆语义字段：
        "prompt_audio": "/data/wavs/a.wav",
    }

    payload = FishAudioDrama3._prepare_infill_prompt(prompt)

    assert payload["window_start"] == 0.56
    assert payload["window_end"] == 2.25
    assert payload["source_audio"] == "/data/wavs/a.wav"
    assert payload["text"] == "有望实现盘活"
    # 克隆字段必须摘掉：lib 端「克隆必须成对」校验会误伤 infilling。
    assert "prompt_audio" not in payload
    assert "prompt_text" not in payload


def test_infill_prompt_accepts_prompt_audio_alias():
    prompt = {
        "text": "hello world",
        "prompt_audio": "/data/wavs/b.wav",
        "window_start": 0.0,
        "window_end": 1.5,
    }

    payload = FishAudioDrama3._prepare_infill_prompt(prompt)

    assert payload["source_audio"] == "/data/wavs/b.wav"
    assert payload["window_start"] == 0.0


@pytest.mark.parametrize(
    "prompt",
    [
        {"text": "x", "source_audio": "/a.wav", "window_start": "a", "window_end": 1.0},
        {
            "text": "x",
            "source_audio": "/a.wav",
            "window_start": -0.1,
            "window_end": 1.0,
        },
        {"text": "x", "source_audio": "/a.wav", "window_start": 2.0, "window_end": 1.0},
        {"text": "x", "window_start": 0.0, "window_end": 1.0},
        {"text": "", "source_audio": "/a.wav", "window_start": 0.0, "window_end": 1.0},
    ],
)
def test_infill_prompt_rejects_bad_input(prompt):
    with pytest.raises(ValueError):
        FishAudioDrama3._prepare_infill_prompt(prompt)


def test_director_note_path_still_works():
    """instruction 路线不被窗口字段影响：无窗口时仍走 Director's note。"""
    prompt = {
        "text": "正文",
        "instruction": "更高兴一点",
        "prompt_audio": "/a.wav",
        "prompt_text": "参考",
    }

    payload = FishAudioDrama3._prepare_prompt(prompt)

    assert payload["text"] == "<|speaker:0|> Direction: 更高兴一点\nLine: 正文"
