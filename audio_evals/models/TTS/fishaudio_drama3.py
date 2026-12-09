"""Fish Audio Drama 3 (35B-A3B MoE) adapter for UltraEval-Audio."""

import json
import logging
import math
import os
import re
import select
import uuid
from typing import Any, Dict

from audio_evals.base import PromptStruct
from audio_evals.isolate import isolated
from audio_evals.models.model import OfflineModel

logger = logging.getLogger(__name__)

# Drama 3's official point-tag examples use [laughs], [sighs], and [coughs]
# at the exact positions where the events should occur.  NV-Bench uses canonical
# capitalized event tags, so rewrite only these model-supported aliases.
# Unsupported tags stay unchanged so NVASR can measure Drama 3's actual NV-Bench
# coverage.
DRAMA3_NV_ALIAS = {
    "[Laughter]": "[laughs]",
    "[Sigh]": "[sighs]",
    "[Cough]": "[coughs]",
}
_DRAMA3_NV_PATTERN = re.compile("|".join(re.escape(tag) for tag in DRAMA3_NV_ALIAS))


def _rewrite_drama3_nv_tags(text: str) -> str:
    return _DRAMA3_NV_PATTERN.sub(lambda match: DRAMA3_NV_ALIAS[match.group(0)], text)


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
    "audio_evals/lib/FishDrama3/main.py",
    # fish-speech 3.0 is not installed from PyPI. Clone the matching GitHub
    # tag on first use so the wrapper does not depend on a pre-synced local
    # checkout.
    pre_command=(
        "mkdir -p ./third_party && "
        "if [ ! -d './third_party/fish-speech/.git' ]; then "
        "git clone --depth 1 --branch v3.0.0-beta "
        "https://github.com/fishaudio/fish-speech.git ./third_party/fish-speech; fi"
    ),
)
class FishAudioDrama3(OfflineModel):
    """Fish Audio Drama 3 model wrapper."""

    def __init__(
        self,
        path: str,
        device: str = "cuda",
        sample_params: Dict[str, Any] = None,
        *args,
        **kwargs,
    ):
        super().__init__(is_chat=True, sample_params=sample_params)
        path = os.path.expanduser(path)
        if not os.path.isdir(path):
            # 注册表里的 path 是 HuggingFace repo id（fishaudio/drama-3，约 42 GiB）：
            # 首次运行走共享下载器落到 init_model/fishaudio/drama-3，集群上复用已有
            # 缓存；传本地目录时行为与之前一致。
            path = self._download_model(path)
        path = os.path.abspath(path)
        if not os.path.isdir(path):
            raise FileNotFoundError(
                f"Drama 3 weights directory does not exist: {path} "
                "(fishaudio/drama-3, about 42 GiB)"
            )
        self.command_args = {
            "path": path,
            "device": device,
        }

    @staticmethod
    def _prepare_prompt(prompt):
        payload = dict(prompt)
        instruction = payload.pop("instruction")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Drama 3 requires non-empty `instruction`")
        text = payload.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Drama 3 requires non-empty `text`")
        # Keep the original instruction text; do not translate or compress it.
        payload["text"] = f"<|speaker:0|> Direction: {instruction}\nLine: {text}"
        return payload

    @staticmethod
    def _prepare_infill_prompt(prompt):
        """Normalize Ming infilling input and remove clone-only fields."""
        payload = dict(prompt)
        source = payload.get("source_audio") or payload.get("prompt_audio")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Drama 3 infilling requires `source_audio`")
        try:
            window_start = float(payload.get("window_start"))
            window_end = float(payload.get("window_end"))
        except (TypeError, ValueError):
            raise ValueError(
                "Drama 3 infilling requires numeric `window_start`/`window_end` (seconds)"
            )
        if not (
            math.isfinite(window_start)
            and math.isfinite(window_end)
            and 0.0 <= window_start <= window_end
        ):
            raise ValueError(
                "Drama 3 infilling requires 0 <= window_start <= window_end, got "
                f"{window_start!r}, {window_end!r}"
            )
        text = payload.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                "Drama 3 infilling requires non-empty `text` (full target text)"
            )
        payload["source_audio"] = source
        payload["window_start"] = window_start
        payload["window_end"] = window_end
        payload.pop("prompt_audio", None)
        payload.pop("prompt_text", None)
        return payload

    def _adapt_prompt(self, prompt: PromptStruct) -> PromptStruct:
        """Rewrite canonical NV-Bench tags into Drama 3 point-tag spellings."""
        payload = _extract_payload(prompt)
        payload.pop("dialect", None)
        if not isinstance(payload.get("text"), str):
            return payload

        rewritten = _rewrite_drama3_nv_tags(payload["text"])
        if rewritten == payload["text"]:
            return payload
        return {**payload, "text": rewritten}

    def _inference(self, prompt, **kwargs):
        payload = self._adapt_prompt(prompt)
        if "window_start" in payload or "window_end" in payload:
            payload = self._prepare_infill_prompt(payload)
        elif "instruction" in payload:
            payload = self._prepare_prompt(payload)
            # Keep the director note and body in a single generation chunk.
            kwargs["single_chunk"] = True
        payload.update(kwargs)
        return _request_via_isolated_process(self.process, payload, "Drama 3")
