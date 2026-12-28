from pathlib import Path
import sys

import numpy as np
import pytest
import soundfile as sf
import yaml

from audio_evals.models.asr.megakernel import MegakernelASR
from audio_evals.utils import make_object


ROOT = Path(__file__).resolve().parents[1]


def write_audio(path, frames=1600, rate=16000, channels=1):
    sf.write(str(path), np.zeros((frames, channels)), rate)
    return str(path)


@pytest.mark.parametrize(
    "model_name,variable,package",
    [
        ("whisper-large-v3-megakernel", "WMK_ROOT", "wmk"),
        ("voxtral-mini-4b-realtime-2602-megakernel", "VOX_ROOT", "vox"),
    ],
)
def test_registered_model_reuses_worker(
    tmp_path, monkeypatch, model_name, variable, package
):
    # Exercise real IPC and the public transcriber API without weights or CUDA.
    root = tmp_path / "prepared checkout"
    interpreter = root / ".venv/bin/python"
    interpreter.parent.mkdir(parents=True)
    interpreter.symlink_to(sys.executable)
    (root / "scripts").mkdir()
    (root / "scripts/env.sh").write_text('export PYTHONPATH="$PWD"\n')
    (root / package).mkdir()
    (root / package / "__init__.py").touch()
    (root / package / "transcriber.py").write_text(
        """
from pathlib import Path

class Transcriber:
    def __init__(self):
        self.calls = 0
        print("loading model")

    def transcribe_file(self, path):
        assert Path(path).is_absolute() and Path(path).is_file()
        self.calls += 1
        if self.calls == 2:
            raise RuntimeError("decoder failed")
        if self.calls == 3:
            return ""
        return f"{self.calls}\\n{Path(path).name}"
"""
    )
    monkeypatch.setenv(variable, str(root))
    registry = yaml.safe_load((ROOT / "registry/model/megakernel-asr.yaml").read_text())
    spec = registry[model_name]
    model = make_object(spec["class"], **spec["args"])
    monkeypatch.chdir(tmp_path)
    wav = write_audio("hello -> there.wav", frames=30 * 16000)
    flac = write_audio("café.flac")
    try:
        assert model.inference({"audio": wav, "language": "en"}) == f"1 {wav}"
        with pytest.raises(RuntimeError, match="decoder failed"):
            model.inference({"audio": wav})
        assert model.inference({"audio": flac}) == ""
        assert model.inference({"audio": flac}) == f"4 {flac}"
    finally:
        model.release()


@pytest.mark.parametrize(
    "options,reason",
    [
        ({"channels": 2}, "mono"),
        ({"rate": 8000}, "16 kHz"),
        ({"frames": 0}, "nonempty"),
        ({"frames": 30 * 16000 + 1}, "30 seconds"),
    ],
)
def test_invalid_audio_fails_before_worker_start(tmp_path, options, reason):
    audio = write_audio(tmp_path / "input.wav", **options)
    model = MegakernelASR("voxtral")
    with pytest.raises(ValueError, match=reason):
        model.inference({"audio": audio})


def test_prompt_and_setup_errors(tmp_path, monkeypatch):
    monkeypatch.delenv("WMK_ROOT", raising=False)
    model = MegakernelASR("whisper")
    with pytest.raises(ValueError, match="simple-asr"):
        model.inference({})
    audio = write_audio(tmp_path / "input.wav")
    with pytest.raises(ValueError, match="English"):
        model.inference({"audio": audio}, language="fr")
    with pytest.raises(RuntimeError, match="WMK_ROOT"):
        model.inference({"audio": audio})
    monkeypatch.setenv("WMK_ROOT", ".")
    with pytest.raises(RuntimeError, match="absolute path"):
        model.inference({"audio": audio})
    assert model.process is None
