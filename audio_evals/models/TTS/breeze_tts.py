"""Breeze TTS 2 (BreezeBlue, 3B) adapter for UltraEval-Audio."""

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

# NV-Bench uses canonical capitalized tags, while Breeze TTS 2's official
# Vocal Events syntax is language-specific: English uses parenthesized event
# names and Chinese uses bracketed Chinese words.  Only aliases documented by
# the model provider are rewritten; unsupported tags stay canonical so scoring
# can expose the model's actual coverage gaps.
BREEZE_TTS2_NV_ALIAS_EN = {
    "[Laughter]": "(laugh)",
    "[Sigh]": "(sigh)",
    "[Cough]": "(cough)",
}
BREEZE_TTS2_NV_ALIAS_ZH = {
    "[Laughter]": "[笑]",
    "[Sigh]": "[叹气]",
    "[Cough]": "[咳嗽]",
}
_BREEZE_TTS2_NV_PATTERN_EN = re.compile(
    "|".join(re.escape(tag) for tag in BREEZE_TTS2_NV_ALIAS_EN)
)
_BREEZE_TTS2_NV_PATTERN_ZH = re.compile(
    "|".join(re.escape(tag) for tag in BREEZE_TTS2_NV_ALIAS_ZH)
)
_CJK_RE = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF]")


def _breeze_tts2_uses_chinese_tags(prompt: dict, text: str) -> bool:
    """Pick Breeze's language-specific Vocal Event syntax without mutating input."""
    language = prompt.get("language")
    if isinstance(language, str):
        code = language.strip().lower()
        if code.startswith("zh") or code == "chinese":
            return True
        if code.startswith("en") or code == "english":
            return False
    # The shared voice-clone prompt does not carry a language field, so use the
    # target script as a conservative fallback.  This is sufficient for NV-Bench's
    # disjoint zh/en subsets and avoids inventing a task-specific prompt.
    return bool(_CJK_RE.search(text))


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


def _request_via_isolated_process(
    process, payload: Dict[str, Any], model_name: str
) -> str:
    """Send a JSON-lines request to the model subprocess and return its result."""
    prefix = f"{uuid.uuid4()}->"

    while True:
        _, writable, _ = select.select([], [process.stdin], [], 180)
        if not writable:
            raise RuntimeError("Write timeout after 180 seconds")
        try:
            process.stdin.write(f"{prefix}{json.dumps(payload, ensure_ascii=False)}\n")
            process.stdin.flush()
            logger.debug("prompt written to %s stdin", model_name)
            break
        except BlockingIOError:
            continue

    while True:
        readable, _, _ = select.select([process.stdout, process.stderr], [], [], 1800)
        if not readable:
            err_msg = f"{model_name} read timeout after 1800 seconds"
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
                        raise RuntimeError(f"{model_name} failed: {result}")
                    logger.info(result)
                elif stream is process.stderr:
                    err = stream.readline().strip()
                    if err:
                        logger.error("Process stderr: %s", err)
        except BlockingIOError as exc:
            logger.error("BlockingIOError occurred: %s", exc)
            continue


@isolated(
    "audio_evals/lib/BreezeTTS/main.py",
    pre_command=(
        "mkdir -p ./third_party && "
        "if [ ! -d './third_party/breeze-tts' ]; then "
        "git clone https://github.com/breezeblue-ai/breeze-tts.git "
        "./third_party/breeze-tts; fi && "
        "git -C ./third_party/breeze-tts checkout 6eba901"
    ),
)
class BreezeTTS2(OfflineModel):
    """Breeze TTS 2 model wrapper."""

    def __init__(
        self,
        path: str,
        fast_all: bool = False,
        sample_params: Dict[str, Any] = None,
        *args,
        **kwargs,
    ):
        super().__init__(is_chat=True, sample_params=sample_params)
        if not os.path.exists(path):
            path = self._download_model(path)
        path = os.path.abspath(os.path.expanduser(path))
        if not os.path.isdir(os.path.join(path, "audio_tokenizer")):
            raise FileNotFoundError(
                "Breeze TTS 2 weights are incomplete: expected audio_tokenizer/ "
                f"inside {path} (BreezeBlue/Breeze-TTS-2, about 7.7 GiB)"
            )

        self.command_args = {"path": path}
        if fast_all:
            self.command_args["fast_all"] = ""

    def _adapt_prompt(self, prompt: PromptStruct, **kwargs) -> PromptStruct:
        """Rewrite canonical NV-Bench tags into Breeze's Vocal Event syntax."""
        payload = _extract_payload(prompt)
        payload.pop("dialect", None)
        if not isinstance(payload.get("text"), str):
            return payload

        text = payload["text"]
        if _breeze_tts2_uses_chinese_tags(payload, text):
            pattern, aliases = _BREEZE_TTS2_NV_PATTERN_ZH, BREEZE_TTS2_NV_ALIAS_ZH
        else:
            pattern, aliases = _BREEZE_TTS2_NV_PATTERN_EN, BREEZE_TTS2_NV_ALIAS_EN
        payload["text"] = pattern.sub(lambda match: aliases[match.group(0)], text)
        return payload

    def _inference(self, prompt: PromptStruct, **kwargs) -> str:
        payload = self._adapt_prompt(prompt, **kwargs)
        payload.update(kwargs)
        return _request_via_isolated_process(self.process, payload, "Breeze TTS 2")
