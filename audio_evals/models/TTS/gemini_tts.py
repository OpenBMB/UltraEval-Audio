import base64
import logging
import os
import re
import tempfile
import wave
from typing import Dict, List, Optional, Union
from urllib.parse import urlparse

import requests

from audio_evals.base import PromptStruct
from audio_evals.models.model import APIModel

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
BASE_URL_ENV_VARS = ("GEMINI_TTS_BASE_URL", "GEMINI_BASE_URL", "GOOGLE_BASE_URL")
API_KEY_ENV_VARS = ("GEMINI_API_KEY", "GOOGLE_API_KEY", "LLM_CENTER_KEY")

# Gemini 3.8 TTS moved the speaker id to ``voiceConfig.voice``; earlier models
# (2.5 / 3.1) only understand ``voiceConfig.prebuiltVoiceConfig.voiceName``.
VOICE_FIELD_SWITCH_VERSION = 3.8


class GeminiTTS(APIModel):
    """Google Gemini Text-to-Speech via the ``generateContent`` API.

    Sets the response modality to ``AUDIO``, sends a ``speechConfig`` and wraps
    the returned raw PCM (signed 16-bit, 24 kHz mono by default) into a WAV
    file, returning its path.

    Controllable surface (mirrors the official API):

    * ``instructions`` — turn-level performance direction. Sent as
      ``parts[].speechMetadata.style`` (Gemini 3.8) which is the official way to
      steer style/tone/accent/pace. This is the "instruction" field: on the
      generateContent API there is no separate top-level ``instructions``
      parameter, styling is carried by ``speechMetadata.style`` (3.8) and by
      free-form natural language inside the transcript (``prompt_prefix``).
    * ``prompt_prefix`` — legacy style prefix, prepended to the text
      (``"Say cheerfully: ..."`` style prompts used by 2.5/3.1 models).
    * ``voice_name`` — one of the 30 prebuilt voices (Kore, Puck, Zephyr, ...).
    * ``speakers`` — ``{"Joe": "Kore", "Jane": "Puck"}`` enables
      ``multiSpeakerVoiceConfig`` (max 2 speakers); mutually exclusive with the
      single ``voiceConfig``.
    * ``turns`` — optional list of ``{"speaker", "text", "style"}`` parts, used
      for multi-speaker dialogues with per-turn ``speechMetadata``.
    * ``language_code`` — BCP-47 code, e.g. ``en-US``; auto-detected otherwise.
    * ``text_normalization`` — ``AUTO`` / ``ENABLED`` / ``DISABLED``.
    * Any other ``generationConfig`` keys (``temperature``, ``seed``, ...) can be
      passed through at call time or via ``sample_params``.

    Endpoint and credential are configurable so the same registry entry works
    against Google's public API or an OpenAI/Gemini-compatible gateway
    (e.g. llm-center):

    * base_url: ``base_url`` > ``GEMINI_TTS_BASE_URL`` > ``GEMINI_BASE_URL`` >
      ``GOOGLE_BASE_URL`` > Google's public v1beta. A trailing ``/models`` is
      optional; ``/v1beta``, ``/llm/v1beta`` and ``/llm/v1`` roots all work.
    * api key: ``api_key`` > ``GEMINI_API_KEY`` > ``GOOGLE_API_KEY`` >
      ``LLM_CENTER_KEY``.
    * auth_style: ``auto`` sends ``x-goog-api-key`` to *.googleapis.com and
      ``Authorization: Bearer`` everywhere else; can be forced to
      ``goog`` / ``bearer`` / ``query``.

    References:
      https://ai.google.dev/gemini-api/docs/speech-generation
      https://ai.google.dev/gemini-api/docs/models/gemini-3.8-flash-tts
    """

    def __init__(
        self,
        model_name: str = "gemini-3.8-flash-tts",
        voice_name: str = "Kore",
        language_code: Optional[str] = None,
        instructions: Optional[str] = None,
        prompt_prefix: Optional[str] = None,
        speakers: Optional[Dict[str, str]] = None,
        turns: Optional[List[Dict[str, str]]] = None,
        text_normalization: Optional[str] = None,
        voice_field: str = "auto",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        auth_style: str = "auto",
        timeout: float = 120.0,
        sample_params: Optional[Dict[str, any]] = None,
    ):
        """
        Args:
            model_name: "gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts",
                "gemini-2.5-flash-preview-tts", "gemini-2.5-pro-preview-tts", ...
            voice_name: prebuilt voice, e.g. Kore/Puck/Charon/Zephyr/Callirrhoe
            language_code: optional BCP-47 code, e.g. "en-US"
            instructions: turn-level style, e.g. "excited, fast-paced"
                (``speechMetadata.style``)
            prompt_prefix: legacy natural-language style prefix prepended to text
            speakers: multi-speaker alias -> voice mapping (max 2)
            turns: per-turn [{"speaker", "text", "style"}] for dialogues
            text_normalization: "AUTO" / "ENABLED" / "DISABLED"
            voice_field: "auto" (3.8+ -> voice, older -> prebuiltVoiceConfig),
                or force "voice" / "prebuilt"
            api_key: Gemini/gateway key; falls back to the env vars above
            base_url: endpoint override; falls back to the env vars above
            auth_style: "auto" | "goog" | "bearer" | "query"
            timeout: per-request timeout in seconds
        """
        super().__init__(is_chat=True, sample_params=sample_params)
        self.model_name = model_name
        self.voice_name = voice_name
        self.language_code = language_code
        self.instructions = instructions
        self.prompt_prefix = prompt_prefix
        self.speakers = dict(speakers) if speakers else None
        self.turns = turns
        self.text_normalization = text_normalization
        self.timeout = timeout

        if self.speakers and len(self.speakers) > 2:
            raise ValueError(
                f"Gemini TTS supports at most 2 speakers, got {len(self.speakers)}"
            )
        self.voice_field = self._resolve_voice_field(voice_field, model_name)

        self.base_url = self._resolve_base_url(base_url)
        self.api_key = self._resolve_api_key(api_key)
        self.auth_style = self._resolve_auth_style(auth_style, self.base_url)
        self.url = self._build_url(self.base_url, self.model_name)

        logger.info(
            "GeminiTTS ready: model=%s voice_field=%s url=%s auth=%s",
            self.model_name,
            self.voice_field,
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

    @staticmethod
    def _resolve_voice_field(voice_field: str, model_name: str) -> str:
        voice_field = (voice_field or "auto").strip().lower()
        if voice_field != "auto":
            if voice_field not in {"voice", "prebuilt"}:
                raise ValueError(
                    f"unsupported voice_field {voice_field!r}, "
                    "expected one of: auto, voice, prebuilt"
                )
            return voice_field
        match = re.search(r"(\d+)\.(\d+)", model_name)
        if match:
            version = float(f"{match.group(1)}.{match.group(2)}")
            if version >= VOICE_FIELD_SWITCH_VERSION:
                return "voice"
        return "prebuilt"

    def _auth_kwargs(self) -> Dict[str, any]:
        if self.auth_style == "goog":
            return {"headers": {"x-goog-api-key": self.api_key}}
        if self.auth_style == "bearer":
            return {"headers": {"Authorization": f"Bearer {self.api_key}"}}
        return {"headers": {}, "params": {"key": self.api_key}}

    def _voice_config(self, voice_name: str) -> Dict[str, any]:
        if self.voice_field == "voice":
            return {"voice": voice_name}
        return {"prebuiltVoiceConfig": {"voiceName": voice_name}}

    def _speech_config(self, voice_name: str) -> Dict[str, any]:
        config: Dict[str, any] = {}
        if self.speakers:
            config["multiSpeakerVoiceConfig"] = {
                "speakerVoiceConfigs": [
                    {"speaker": alias, "voiceConfig": self._voice_config(voice)}
                    for alias, voice in self.speakers.items()
                ]
            }
        else:
            config["voiceConfig"] = self._voice_config(voice_name)
        if self.language_code:
            config["languageCode"] = self.language_code
        if self.text_normalization:
            config["textNormalization"] = self.text_normalization
        return config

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

    @staticmethod
    def _parse_channels(mime_type: str, default: int = 1) -> int:
        if not mime_type:
            return default
        match = re.search(r"channels=(\d+)", mime_type)
        if match:
            return int(match.group(1))
        return default

    def _build_parts(
        self,
        text: str,
        style: Optional[str],
    ) -> List[Dict[str, any]]:
        if self.turns:
            parts = []
            for turn in self.turns:
                if not isinstance(turn, dict):
                    raise ValueError(
                        "turns must be a list of {speaker, text, style} dicts"
                    )
                turn_text = turn.get("text", "")
                if not turn_text:
                    raise ValueError("every turn requires a non-empty text")
                part: Dict[str, any] = {"text": turn_text}
                metadata: Dict[str, str] = {}
                speaker = turn.get("speaker")
                if speaker:
                    if self.speakers and speaker not in self.speakers:
                        raise ValueError(
                            f"turn speaker {speaker!r} is not configured in speakers"
                        )
                    metadata["speaker"] = speaker
                turn_style = turn.get("style", style)
                if turn_style:
                    metadata["style"] = turn_style
                if metadata:
                    part["speechMetadata"] = metadata
                parts.append(part)
            return parts

        if self.prompt_prefix:
            text = f"{self.prompt_prefix}\n\n{text}"
        part = {"text": text}
        if style:
            part["speechMetadata"] = {"style": style}
        return [part]

    # ------------------------------------------------------------------ request
    def _inference(self, prompt: PromptStruct, **kwargs) -> str:
        text = self._extract_text(prompt)
        if not text and not self.turns:
            raise ValueError("No text found in prompt for TTS")

        voice_name = kwargs.pop("voice_name", self.voice_name)
        language_code = kwargs.pop("language", self.language_code)
        style = kwargs.pop("instructions", self.instructions)
        style = kwargs.pop("style", style)

        speech_config = self._speech_config(voice_name)
        if language_code:
            speech_config["languageCode"] = language_code

        generation_config = {
            "responseModalities": ["AUDIO"],
            "speechConfig": speech_config,
        }
        generation_config.update(kwargs)

        payload = {
            "contents": [{"role": "user", "parts": self._build_parts(text, style)}],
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
        channels = self._parse_channels(mime_type)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            out_path = f.name
        with wave.open(out_path, "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(2)  # signed 16-bit PCM
            wf.setframerate(sample_rate)
            wf.writeframes(pcm_bytes)

        logger.info(
            "Gemini TTS audio saved to %s (%d Hz, %d ch)",
            out_path,
            sample_rate,
            channels,
        )
        return out_path
