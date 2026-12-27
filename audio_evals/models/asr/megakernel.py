"""File ASR with a resident worker in a separately built CUDA environment."""

import atexit
import json
import os
from pathlib import Path
import select
import subprocess
import uuid

import soundfile as sf

from audio_evals.base import PromptStruct
from audio_evals.models.model import OfflineModel


WORKER = Path(__file__).resolve().parents[2] / "lib" / "MegakernelASR" / "main.py"
ROOT_VARS = {"whisper": "WMK_ROOT", "voxtral": "VOX_ROOT"}


def audio_path(prompt: PromptStruct, language=None) -> str:
    if not isinstance(prompt, dict) or not prompt.get("audio"):
        raise ValueError("Expected a local audio path; use --prompt simple-asr")
    language = prompt.get("language") or language
    if language and language.lower() not in ("en", "english"):
        raise ValueError("The megakernel file adapters support English only")

    path = Path(prompt["audio"]).resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"Not an audio file: {path}")
    info = sf.info(str(path))
    if info.format not in ("WAV", "WAVEX", "FLAC") or (
        info.channels,
        info.samplerate,
    ) != (1, 16000):
        raise ValueError("Expected mono 16 kHz WAV or FLAC audio")
    if not 0 < info.frames <= 30 * info.samplerate:
        raise ValueError("Expected nonempty audio of at most 30 seconds")
    return str(path)


class MegakernelASR(OfflineModel):
    def __init__(self, backend: str):
        super().__init__(is_chat=False)
        self.backend = backend
        self.process = None

    def _start_worker(self):
        variable = ROOT_VARS[self.backend]
        root = Path(os.environ.get(variable, ""))
        if (
            not root.is_absolute()
            or not (root / "scripts/env.sh").is_file()
            or not (root / ".venv/bin/python").is_file()
        ):
            raise RuntimeError(
                f"Set {variable} to the absolute path of the prepared {self.backend} checkout"
            )
        # These native extensions require their original build environments. Do
        # not let the automatic environment installer alter either checkout.
        self.process = subprocess.Popen(
            [
                "bash",
                "-c",
                'source scripts/env.sh && exec .venv/bin/python -u "$1" "$2"',
                "megakernel-asr",
                str(WORKER),
                self.backend,
            ],
            cwd=root,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            encoding="utf-8",
        )
        atexit.register(self.release)

    def release(self):
        if self.process is None:
            return
        atexit.unregister(self.release)
        worker, self.process = self.process, None
        try:
            worker.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            worker.kill()
            worker.communicate()

    def _inference(self, prompt: PromptStruct, **kwargs) -> str:
        path = audio_path(prompt, kwargs.get("language"))
        if self.process is None:
            self._start_worker()
        worker = self.process
        prefix = f"{uuid.uuid4()}->"
        worker.stdin.write(prefix + json.dumps({"audio": path}) + "\n")
        worker.stdin.flush()
        if not select.select([worker.stdout], [], [], 600)[0]:
            self.release()
            raise TimeoutError(f"Timed out waiting for {self.backend} transcription")
        reply = worker.stdout.readline().rstrip("\r\n")
        if reply.startswith("Error:"):
            raise RuntimeError(f"{self.backend} failed: {reply[6:].strip()}")
        if not reply.startswith(prefix):
            self.release()
            raise RuntimeError(
                f"No valid reply from {self.backend} worker; check stderr"
            )
        worker.stdin.write(f"{prefix}close\n")
        worker.stdin.flush()
        return reply[len(prefix) :]
