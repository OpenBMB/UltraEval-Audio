"""IndexTTS-2.5 zero-shot voice-cloning adapter."""

import json
import logging
import os
import re
import select
import uuid
from typing import Any, Dict

from audio_evals.base import PromptStruct
from audio_evals.isolate import isolated
from audio_evals.models.model import OfflineModel

logger = logging.getLogger(__name__)

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_KANA_RE = re.compile(r"[\u3040-\u30FF]")
_HAN_RE = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF]")
_SPANISH_ACCENT_RE = re.compile(r"[áéíóúüñÁÉÍÓÚÜÑ¿¡]", re.IGNORECASE)
_SPANISH_WORD_RE = re.compile(
    r"\b(?:que|los|las|una|para|pero|como|más|porque|cuando|puede|está|señor)\b",
    re.IGNORECASE,
)


def _detect_language(text: str, prompt_text: str = "") -> str:
    """Infer one of IndexTTS-2.5's supported languages from prompt scripts.

    The shared voice-clone prompt has no language field, so this is a fallback
    for datasets such as CV3 that encode language only in their split names.
    An explicit `language` prompt field always takes precedence.
    """
    content = f"{text}\n{prompt_text}"
    if _ARABIC_RE.search(content):
        return "ar"
    if _KANA_RE.search(content):
        return "ja"
    if _HAN_RE.search(content):
        return "zh"
    spanish_words = _SPANISH_WORD_RE.findall(content)
    if _SPANISH_ACCENT_RE.search(content) or len(spanish_words) >= 2:
        return "es"
    return "en"


def _extract_payload(prompt: PromptStruct) -> Dict[str, Any]:
    """Normalize the prompt contract used by UltraEval-Audio into a flat dict."""
    if isinstance(prompt, dict):
        return dict(prompt)
    if isinstance(prompt, list):
        payload: Dict[str, Any] = {}
        for message in prompt:
            for item in message.get("contents", []):
                if item["type"] == "text":
                    payload[item.get("key", "text")] = item["value"]
                elif item["type"] == "audio":
                    payload[item.get("key", "prompt_audio")] = item["value"]
        return payload
    return {"text": str(prompt)}


def _request_via_isolated_process(process, payload: Dict[str, Any]) -> str:
    """Send a JSON-lines request to the IndexTTS-2.5 subprocess."""
    prefix = f"{uuid.uuid4()}->"

    while True:
        _, writable, _ = select.select([], [process.stdin], [], 180)
        if not writable:
            raise RuntimeError("Write timeout after 180 seconds")
        try:
            process.stdin.write(f"{prefix}{json.dumps(payload, ensure_ascii=False)}\n")
            process.stdin.flush()
            logger.debug("prompt written to IndexTTS-2.5 stdin")
            break
        except BlockingIOError:
            continue

    while True:
        readable, _, _ = select.select([process.stdout, process.stderr], [], [], 1800)
        if not readable:
            err_msg = "IndexTTS-2.5 read timeout after 1800 seconds"
            logger.error(err_msg)
            raise RuntimeError(err_msg)

        try:
            for stream in readable:
                if stream is process.stdout:
                    result = stream.readline().strip()
                    if not result:
                        continue
                    if result.startswith(prefix):
                        process.stdin.write(f"{prefix}close\n")
                        process.stdin.flush()
                        return result[len(prefix) :]
                    if result.startswith("Error:"):
                        raise RuntimeError(f"IndexTTS-2.5 failed: {result}")
                    logger.info(result)
                elif stream is process.stderr:
                    err = stream.readline().strip()
                    if err:
                        logger.error("Process stderr: %s", err)
        except BlockingIOError as exc:
            logger.error("BlockingIOError occurred: %s", exc)
            continue


@isolated(
    "audio_evals/lib/index-tts2_5/main.py",
    pre_command=(
        "mkdir -p ./third_party && "
        "if [ ! -d './third_party/index-tts' ]; then "
        "git clone https://github.com/index-tts/index-tts.git "
        "./third_party/index-tts; fi && "
        "git -C ./third_party/index-tts checkout "
        "39207d91c30899cad1e7c1b9eb678c241f678e55 && "
        "uv pip install -e ./third_party/index-tts"
    ),
)
class IndexTTS25(OfflineModel):
    """IndexTTS-2.5 model wrapper."""

    def __init__(
        self,
        model_dir: str,
        config_path: str = "",
        use_bf16: bool = True,
        sample_params: Dict[str, Any] = None,
        *args,
        **kwargs,
    ):
        super().__init__(is_chat=True, sample_params=sample_params)
        if not os.path.isdir(model_dir):
            model_dir = self._download_model(model_dir)
        model_dir = os.path.abspath(os.path.expanduser(model_dir))
        config_path = os.path.abspath(
            os.path.expanduser(config_path or os.path.join(model_dir, "config.yaml"))
        )
        if not os.path.isfile(config_path):
            raise FileNotFoundError(
                f"IndexTTS-2.5 config does not exist: {config_path}"
            )

        self.command_args = {
            "model_dir": model_dir,
            "config_path": config_path,
        }
        if use_bf16:
            self.command_args["use_bf16"] = ""

    def _adapt_prompt(self, prompt: PromptStruct) -> Dict[str, Any]:
        """Validate the fields used by IndexTTS-2.5 voice cloning."""
        payload = _extract_payload(prompt)
        text = payload.get("text")
        prompt_audio = payload.get("prompt_audio")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("IndexTTS-2.5 requires non-empty `text`")
        if not isinstance(prompt_audio, str) or not prompt_audio.strip():
            raise ValueError("IndexTTS-2.5 requires `prompt_audio`")

        # IndexTTS has no constructor-level language switch; each request passes
        # the dataset language to the subprocess.  The shared prompt has no
        # language field, so infer it from the text when the dataset omits it.
        language = payload.pop("language", "")
        if not str(language).strip():
            language = _detect_language(text, str(payload.get("prompt_text") or ""))
        payload.pop("dialect", None)
        payload.pop("prompt_text", None)
        payload.pop("reference_audio", None)
        payload["language"] = language
        return payload

    def _inference(self, prompt: PromptStruct, **kwargs) -> str:
        payload = self._adapt_prompt(prompt)
        payload.update(kwargs)
        return _request_via_isolated_process(self.process, payload)
