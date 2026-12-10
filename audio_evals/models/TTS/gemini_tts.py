import base64
import logging
import os
import re
import tempfile
import wave
from typing import Dict, Optional
from urllib.parse import urlparse

import requests

from audio_evals.base import PromptStruct
from audio_evals.models.model import APIModel

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
BASE_URL_ENV_VARS = ("GEMINI_TTS_BASE_URL", "GEMINI_BASE_URL", "GOOGLE_BASE_URL")
API_KEY_ENV_VARS = ("GEMINI_API_KEY", "GOOGLE_API_KEY", "LLM_CENTER_KEY")


class GeminiTTS(APIModel):
    """Google Gemini Text-to-Speech via the ``generateContent`` API.

    Sets the response modality to ``AUDIO`` and passes a ``speechConfig`` with a
    prebuilt voice. The API returns base64-encoded raw PCM (signed 16-bit,
    24000 Hz, mono by default); this class wraps it into a WAV file and returns
    the file path.

    Both the endpoint and the credential are configurable so the same registry
    entry works against Google's public API or an OpenAI/Gemini-compatible
    gateway (e.g. llm-center):

    * base_url: ``base_url`` argument > ``GEMINI_TTS_BASE_URL`` >
      ``GEMINI_BASE_URL`` > ``GOOGLE_BASE_URL`` > Google's public v1beta.
      A trailing ``/models`` is optional; ``/v1beta``-style, ``/llm/v1beta``-style
      and ``/llm/v1``-style roots are all accepted.
    * api key: ``api_key`` argument > ``GEMINI_API_KEY`` > ``GOOGLE_API_KEY`` >
      ``LLM_CENTER_KEY``.
    * auth_style: ``auto`` (default) sends ``x-goog-api-key`` to *.googleapis.com
      and ``Authorization: Bearer`` everywhere else; can be forced to
      ``goog`` / ``bearer`` / ``query``.

    Reference: https://ai.google.dev/gemini-api/docs/speech-generation
    """

    def __init__(
        self,
        model_name: str = "gemini-3.1-flash-tts-preview",
        voice_name: str = "Kore",
        language_code: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        auth_style: str = "auto",
        timeout: float = 120.0,
        sample_params: Optional[Dict[str, any]] = None,
    ):
        """
        Args:
            model_name: e.g. "gemini-3.1-flash-tts-preview",
                "gemini-2.5-flash-preview-tts", "gemini-2.5-pro-preview-tts"
            voice_name: one of the 30 prebuilt voices (e.g. Kore, Puck, Zephyr ...)
            language_code: optional BCP-47 code (e.g. "en-us"); auto-detected if omitted
            api_key: Gemini/gateway key; falls back to the env vars listed above
            base_url: endpoint override; falls back to the env vars listed above
            auth_style: "auto" | "goog" | "bearer" | "query"
            timeout: per-request timeout in seconds
        """
        super().__init__(is_chat=True, sample_params=sample_params)
        self.model_name = model_name
        self.voice_name = voice_name
        self.language_code = language_code
        self.timeout = timeout

        self.base_url = self._resolve_base_url(base_url)
        self.api_key = self._resolve_api_key(api_key)
        self.auth_style = self._resolve_auth_style(auth_style, self.base_url)
        self.url = self._build_url(self.base_url, self.model_name)

        logger.info(
            "GeminiTTS ready: model=%s url=%s auth=%s",
            self.model_name,
            self.url,
            self.auth_style,
        )

    # ------------------------------------------------------------------ config
    @staticmethod
    def _resolve_base_url(base_url: Optional[str]) -> str:
        if base_url:
            return base_url.strip().rstrip("/")
        for env_var in BASE_URL_ENV_VARS:
            value = os.environ.get(env_var)
            if value and value.strip():
                logger.info("GeminiTTS base_url taken from %s", env_var)
                return value.strip().rstrip("/")
        return DEFAULT_BASE_URL

    @staticmethod
    def _build_url(base_url: str, model_name: str) -> str:
        """Accept a root like .../v1beta, .../v1beta/models or .../llm/v1."""
        base = base_url.rstrip("/")
        if not base.endswith("/models"):
            base = f"{base}/models"
        return f"{base}/{model_name}:generateContent"

    @staticmethod
    def _resolve_api_key(api_key: Optional[str]) -> str:
        if api_key:
            return api_key.strip()
        for env_var in API_KEY_ENV_VARS:
            value = os.environ.get(env_var)
            if value and value.strip():
                logger.info("GeminiTTS api key taken from %s", env_var)
                return value.strip()
        raise ValueError(
            "Gemini TTS API key is required. Pass api_key or set one of "
            f"{', '.join(API_KEY_ENV_VARS)} in the environment."
        )

    @staticmethod
    def _resolve_auth_style(auth_style: str, base_url: str) -> str:
        auth_style = (auth_style or "auto").strip().lower()
        if auth_style != "auto":
            if auth_style not in {"goog", "bearer", "query"}:
                raise ValueError(
                    f"unsupported auth_style {auth_style!r}, "
                    "expected one of: auto, goog, bearer, query"
                )
            return auth_style
        host = (urlparse(base_url).hostname or "").lower()
        if host == "generativelanguage.googleapis.com" or host.endswith(
            ".googleapis.com"
        ):
            return "goog"
        return "bearer"

    def _auth_kwargs(self) -> Dict[str, any]:
        if self.auth_style == "goog":
            return {"headers": {"x-goog-api-key": self.api_key}}
        if self.auth_style == "bearer":
            return {"headers": {"Authorization": f"Bearer {self.api_key}"}}
        return {"headers": {}, "params": {"key": self.api_key}}

    # ------------------------------------------------------------------ prompt
    @staticmethod
    def _extract_text(prompt: PromptStruct) -> str:
        if isinstance(prompt, dict):
            return prompt.get("text", "")
        if isinstance(prompt, list):
            for msg in prompt:
                for c in msg.get("contents", []):
                    if c.get("type") == "text":
                        return c.get("value", "")
            return ""
        return str(prompt)

    @staticmethod
    def _parse_sample_rate(mime_type: str, default: int = 24000) -> int:
        if not mime_type:
            return default
        match = re.search(r"rate=(\d+)", mime_type)
        if match:
            return int(match.group(1))
        return default

    # ------------------------------------------------------------------ request
    def _inference(self, prompt: PromptStruct, **kwargs) -> str:
        text = self._extract_text(prompt)
        if not text:
            raise ValueError("No text found in prompt for TTS")

        voice_name = kwargs.pop("voice_name", self.voice_name)
        language_code = kwargs.pop("language", self.language_code)

        speech_config = {
            "voiceConfig": {
                "prebuiltVoiceConfig": {"voiceName": voice_name},
            }
        }
        if language_code:
            speech_config["languageCode"] = language_code

        generation_config = {
            "responseModalities": ["AUDIO"],
            "speechConfig": speech_config,
        }
        generation_config.update(kwargs)

        payload = {
            "contents": [{"parts": [{"text": text}]}],
            "generationConfig": generation_config,
        }

        auth = self._auth_kwargs()
        headers = {"Content-Type": "application/json"}
        headers.update(auth.get("headers", {}))

        response = requests.post(
            self.url,
            json=payload,
            headers=headers,
            params=auth.get("params"),
            timeout=self.timeout,
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"Gemini TTS request failed, status: {response.status_code}, "
                f"url: {self.url}, {response.text}"
            )

        data = response.json()
        try:
            part = data["candidates"][0]["content"]["parts"][0]
            inline_data = part["inlineData"]
            audio_b64 = inline_data["data"]
            mime_type = inline_data.get("mimeType", "")
        except (KeyError, IndexError) as e:
            raise RuntimeError(f"Unexpected Gemini TTS response: {data}") from e

        pcm_bytes = base64.b64decode(audio_b64)
        sample_rate = self._parse_sample_rate(mime_type)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            out_path = f.name
        with wave.open(out_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # signed 16-bit PCM
            wf.setframerate(sample_rate)
            wf.writeframes(pcm_bytes)

        logger.info(f"Gemini TTS audio saved to {out_path}")
        return out_path
