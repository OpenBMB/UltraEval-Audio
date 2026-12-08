"""IndexTTS-2.5 isolated inference subprocess."""

import argparse
import json
import logging
import os
import sys
import tempfile
import time

import soundfile as sf

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def normalize_language(raw: str, mapping=None) -> str:
    """Map dataset language labels to the codes IndexTTS expects."""
    if mapping is None:
        from indextts.utils.tokenizer import TO_LANGUAGE_CODE

        mapping = TO_LANGUAGE_CODE
    value = raw.strip()
    return mapping.get(value.lower(), value)


class IndexTTS25Processor:
    def __init__(self, tts):
        self.tts = tts
        self.warmed_up = False

    def _warmup(self, prompt_audio: str, language: str) -> None:
        """Compile kernels with one short request before the first result.

        The prompt audio comes from the first evaluation request, so no extra
        reference audio needs to be committed to this repository.
        """
        warmup_text = {
            "zh": "你好。",
            "en": "Hello.",
            "ja": "こんにちは。",
            "es": "Hola.",
            "ar": "مرحبا.",
        }.get(language, "Hello.")
        output_path = ""
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as output:
                output_path = output.name
            self.tts.infer(
                spk_audio_prompt=prompt_audio,
                text=warmup_text,
                output_path=output_path,
                lang=language,
                duration_factor=1.0,
                verbose=False,
            )
            logger.info("IndexTTS-2.5 warmup inference finished")
        except Exception:
            logger.exception(
                "IndexTTS-2.5 warmup inference failed; continuing without warmup"
            )
        finally:
            if output_path:
                try:
                    os.remove(output_path)
                except FileNotFoundError:
                    pass

    def generate(self, payload):
        text = payload.pop("text")
        prompt_audio = payload.pop("prompt_audio")
        raw_language = str(payload.pop("language", "zh"))
        language = normalize_language(raw_language)
        if language != raw_language.strip():
            logger.info("normalized language %r -> %r", raw_language, language)
        duration_factor = float(payload.pop("duration_factor", 1.0))

        if not self.warmed_up and os.environ.get("SKIP_INDEX_TTS_WARMUP") != "1":
            self._warmup(prompt_audio, language)
            self.warmed_up = True

        started = time.perf_counter()
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as output:
            output_path = output.name
        self.tts.infer(
            spk_audio_prompt=prompt_audio,
            text=text,
            output_path=output_path,
            lang=language,
            duration_factor=duration_factor,
            verbose=False,
            **payload,
        )
        elapsed = time.perf_counter() - started
        if not os.path.isfile(output_path):
            raise FileNotFoundError(f"IndexTTS-2.5 did not create {output_path}")

        info = sf.info(output_path)
        duration = float(info.frames) / float(info.samplerate)
        return {
            "audio": output_path,
            "RTF": elapsed / duration if duration > 0 else 0.0,
        }


def _serve(processor: IndexTTS25Processor) -> None:
    logger.info("IndexTTS-2.5 main.py ready, waiting for requests")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        anchor = line.find("->")
        if anchor == -1:
            print(f"Error: invalid request (no '->'): {line[:80]}", flush=True)
            continue

        prefix = line[: anchor + 2]
        request = line[anchor + 2 :]
        if request == "close":
            continue
        try:
            payload = json.loads(request)
            if not isinstance(payload, dict):
                raise TypeError(f"prompt must be a dict, got {type(payload).__name__}")
            result = processor.generate(payload)
            response = json.dumps(result, ensure_ascii=False)
        except Exception as exc:
            logger.exception("IndexTTS-2.5 synthesis failed")
            response = f"Error: {type(exc).__name__}: {exc}"
        print(prefix + response, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--config_path", required=True)
    parser.add_argument("--use_bf16", action="store_true")
    args = parser.parse_args()

    logger.info("Loading IndexTTS-2.5 from %s", args.model_dir)
    from indextts.infer_v2_5 import IndexTTS2

    tts = IndexTTS2(
        cfg_path=args.config_path,
        model_dir=args.model_dir,
        use_bf16=args.use_bf16,
        use_cuda_kernel=False,
        use_qwen_emo=False,
    )
    logger.info("IndexTTS-2.5 loaded")
    _serve(IndexTTS25Processor(tts))


if __name__ == "__main__":
    main()
