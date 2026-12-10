import base64
import logging
import os
import re
import tempfile
import wave
from typing import Dict, List, Optional, Tuple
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

# Prompt fields that only make sense for voice-clone models. Gemini TTS accepts
# text-only input, so seeing them means the wrong prompt was paired with it.
AUDIO_PROMPT_FIELDS = (
    "prompt_audio",
    "reference_audio",
    "reference_audio_url",
    "prompt_text",
    "WavPath",
)

# (text, style instruction, language, voice) recognised in a prompt payload.
PROMPT_FIELDS = (
    "text",
    "instruction",
    "instruct",
    "style",
    "language_code",
    "language_hints",
    "language",
    "voice",
    "speaker",
)

PREBUILT_VOICES = frozenset(
    """
    Zephyr Puck Charon Kore Fenrir Leda Orus Aoede Callirrhoe Autonoe Enceladus
    Iapetus Umbriel Algieba Despina Erinome Algenib Rasalgethi Laomedeia Achernar
    Alnilam Schedar Gacrux Pulcherrima Achird Zubenelgenubi Vindemiatrix
    Sadachbia Sadaltager Sulafat
    """.split()
)

_BCP47_RE = re.compile(r"^[A-Za-z]{2,3}(?:[-_][A-Za-z0-9]{2,8})*$")


class GeminiTTS(APIModel):
    """Google Gemini Text-to-Speech via the ``generateContent`` API.

    Sets the response modality to ``AUDIO``, sends a ``speechConfig`` and wraps
    the returned raw PCM (signed 16-bit, 24 kHz mono by default) into a WAV
    file, returning its path.

    Prompt contract (same as the other TTS models in this repo):

    * ``str`` or ``{"text": ...}`` (registry/prompt/tts.yaml ``tts``) — plain
      text to synthesize.
    * ``{"text": ..., "instruction": ...}`` (``instruct-tts``) — the style
      instruction is honoured: Gemini 3.8 receives it as
      ``parts[].speechMetadata.style``; 2.5/3.1 (no metadata support) get it
      prepended to the transcript, which is the documented way to steer style
      on those models.
      ``instruct`` / ``style`` are accepted as aliases.
    * multilingual prompts (``qwen3-tts``, ``qwen_audio_tts``, ``tts.yaml``):
      ``language_code`` / ``language_hints[0]`` / BCP-47 ``language`` map to
      ``speechConfig.languageCode``; a free-form ``language`` word (e.g.
      ``"Chinese"``) and a dataset-column ``speaker``/``voice`` that is not one
      of the 30 prebuilt voices are ignored (warning), since Gemini voices are
      fixed prebuilt names.
    * chat-style prompts (``emergent-tts-*``): the ``user`` text is used
      verbatim; ``system`` messages are ignored because TTS models take
      text-only input and styling lives in the transcript.
    * voice-clone prompts (``prompt_audio`` / ``prompt_text`` / ``WavPath``)
      raise — Gemini TTS cannot clone a voice.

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
        speakers: Optional[Dict[str, str]] = None,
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
            voice_name: default prebuilt voice (Kore/Puck/Charon/Zephyr/...);
                a prompt may override it with ``voice``
            language_code: default BCP-47 code; a prompt may override it
            speakers: multi-speaker alias -> voice mapping (max 2), mutual
                exclusive with the single ``voice_name`` path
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
        self.speakers = dict(speakers) if speakers else None
        self.text_normalization = text_normalization
        self.timeout = timeout

        if self.voice_name and self.voice_name not in PREBUILT_VOICES:
            logger.warning(
                "GeminiTTS: %r is not a known prebuilt voice", self.voice_name
            )
        if self.speakers and len(self.speakers) > 2:
            raise ValueError(
                f"Gemini TTS supports at most 2 speakers, got {len(self.speakers)}"
            )
        if self.speakers:
            unknown = [v for v in self.speakers.values() if v not in PREBUILT_VOICES]
            if unknown:
                raise ValueError(
                    f"unknown Gemini prebuilt voice(s): {unknown}; "
                    f"expected one of {sorted(PREBUILT_VOICES)}"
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

    def _speech_config(
        self, voice_name: str, language_code: Optional[str]
    ) -> Dict[str, any]:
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
        if language_code:
            config["languageCode"] = language_code
        if self.text_normalization:
            config["textNormalization"] = self.text_normalization
        return config

    # ------------------------------------------------------------------ prompt
    @classmethod
    def _parse_prompt(
        cls, prompt: PromptStruct
    ) -> Tuple[str, Optional[str], Optional[str], Optional[str]]:
        """Return ``(text, style, language_code, voice)`` from a rendered prompt.

        Handles the prompt shapes used by the TTS datasets: bare text, the
        ``tts`` / ``instruct-tts`` dicts, multilingual dicts and chat-style
        message lists.
        """
        text: Optional[str] = None
        style: Optional[str] = None
        language: Optional[str] = None
        voice: Optional[str] = None

        if isinstance(prompt, str):
            text = prompt
        elif isinstance(prompt, dict):
            payload = dict(prompt)
            text = payload.pop("text", None)
            style = payload.pop("instruction", None)
            if not style:
                style = payload.pop("instruct", None)
            if not style:
                style = payload.pop("style", None)

            language = payload.pop("language_code", None)
            if not language:
                hints = payload.pop("language_hints", None)
                if isinstance(hints, (list, tuple)) and hints:
                    language = str(hints[0])
            if not language:
                lang = payload.pop("language", None)
                if isinstance(lang, str) and _BCP47_RE.match(lang):
                    language = lang
                elif lang:
                    logger.info(
                        "GeminiTTS: ignoring free-form language %r "
                        "(expected a BCP-47 code such as en-US)",
                        lang,
                    )

            candidate = payload.pop("voice", None) or payload.pop("speaker", None)
            if candidate:
                if str(candidate) in PREBUILT_VOICES:
                    voice = str(candidate)
                else:
                    logger.warning(
                        "GeminiTTS: ignoring voice/speaker %r from the prompt "
                        "(not a prebuilt Gemini voice)",
                        candidate,
                    )

            audio_fields = sorted(k for k in payload if k in AUDIO_PROMPT_FIELDS)
            if audio_fields:
                raise ValueError(
                    "Gemini TTS accepts text-only input; the prompt carries "
                    f"voice-clone field(s) {audio_fields}. Use a text or "
                    "instruction prompt instead of a voice-clone prompt."
                )
            unknown = sorted(set(payload) - set(PROMPT_FIELDS))
            if unknown:
                raise ValueError(
                    "Gemini TTS does not accept {} in the prompt. Supported "
                    "fields: {}.".format(", ".join(unknown), ", ".join(PROMPT_FIELDS))
                )
        elif isinstance(prompt, list):
            text_parts: List[str] = []
            style_parts: List[str] = []
            for message in prompt:
                if not isinstance(message, dict):
                    raise TypeError("chat prompts must be a list of message dicts")
                role = message.get("role", "user")
                for content in message.get("contents", []) or []:
                    ctype = content.get("type")
                    value = content.get("value")
                    if ctype == "text":
                        if role == "system":
                            logger.info(
                                "GeminiTTS: ignoring system message (TTS takes "
                                "text-only input; style comes from the transcript)"
                            )
                            continue
                        text_parts.append(value or "")
                    elif ctype in ("instruction", "instruct", "style"):
                        style_parts.append(value or "")
                    elif ctype in ("audio", "image", "video"):
                        raise ValueError(
                            f"Gemini TTS accepts text-only input, got {ctype!r}"
                        )
                    else:
                        raise ValueError(f"unsupported prompt content type {ctype!r}")
            text = "\n\n".join(p for p in text_parts if p) or None
            style = "\n\n".join(p for p in style_parts if p) or None
        else:
            raise TypeError(
                "Gemini TTS expects a string, a prompt dict or a chat message list, "
                f"got {type(prompt)!r}"
            )

        if not isinstance(text, str) or not text.strip():
            raise ValueError("prompt must contain a non-empty 'text' field")
        return text, style, language, voice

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

    # ------------------------------------------------------------------ request
    def _inference(self, prompt: PromptStruct, **kwargs) -> str:
        text, style, language, voice = self._parse_prompt(prompt)

        style = kwargs.pop("instructions", None) or kwargs.pop("style", None) or style
        voice_name = kwargs.pop("voice_name", None) or voice or self.voice_name
        language_code = kwargs.pop("language", None) or language or self.language_code

        part: Dict[str, any] = {}
        if style and self.voice_field == "voice":
            part["speechMetadata"] = {"style": style}
        elif style:
            # 2.5/3.1 have no speechMetadata; the documented way to steer them
            # is natural language in the transcript.
            text = f"{style}\n\n{text}"
        part["text"] = text

        generation_config = {
            "responseModalities": ["AUDIO"],
            "speechConfig": self._speech_config(voice_name, language_code),
        }
        generation_config.update(kwargs)

        payload = {
            "contents": [{"role": "user", "parts": [part]}],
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
            audio_part = data["candidates"][0]["content"]["parts"][0]
            inline_data = audio_part["inlineData"]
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
