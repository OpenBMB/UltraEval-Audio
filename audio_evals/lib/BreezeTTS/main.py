"""Breeze TTS 2 (BreezeBlue, 3B) isolated subprocess."""

import argparse
import json
import logging
import os
import select
import sys
import tempfile
import time
import uuid
from dataclasses import replace
from pathlib import Path

print("[BreezeTTS] subprocess started, importing deps...", file=sys.stderr, flush=True)

BREEZE_ROOT = os.path.join(os.getcwd(), "third_party", "breeze-tts")
if os.path.isdir(BREEZE_ROOT):
    sys.path.insert(0, BREEZE_ROOT)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from breeze_infer.runtime import (  # noqa: E402
    load_runtime,
    resolve_device,
    set_all_seeds,
    update_generation_config_for_breeze,
)
from breeze_infer.templates import (  # noqa: E402
    get_template,
    prepare_inputs,
    select_template_name,
)
from models.fast_streaming import (  # noqa: E402
    FastBreezeStreamingRuntime,
    FastStreamingConfig,
)
from models.warmup_profile import load_warmup_profile  # noqa: E402

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("breeze_tts")

MAX_NEW_TOKENS = 1500
MAX_SEQ_LEN = 2048
REPETITION_PENALTY = 1.1
FAST_CONFIG = Path(BREEZE_ROOT) / "configs" / "fast.json"


class BreezeProcessor:
    def __init__(self, path: str, fast_all: bool):
        t0 = time.time()
        logger.info("Loading Breeze TTS 2 from %s (fast_all=%s)", path, fast_all)
        self.tokenizer, self.model, self.audio_tokenizer = load_runtime(
            Path(path), device=resolve_device(), attn_implementation="eager"
        )
        update_generation_config_for_breeze(self.model)
        config = FastStreamingConfig(
            max_new_tokens=MAX_NEW_TOKENS,
            max_seq_len=MAX_SEQ_LEN,
            fast_all=True if fast_all else None,
            repetition_penalty=REPETITION_PENALTY,
        )
        self.runtime = FastBreezeStreamingRuntime(
            self.model, self.audio_tokenizer, config, tokenizer=self.tokenizer
        )
        if self.runtime.fast_enabled:
            profile = load_warmup_profile(FAST_CONFIG)
            profile = replace(
                profile, codec_chunk_frames=self.runtime.codec_chunk_frames
            )
            manifest = self.runtime.warmup_from_profile(profile)
            logger.info("fast warmup: %.1f ms", manifest["total_elapsed_ms"])
        logger.info("Breeze TTS 2 loaded in %.1f s", time.time() - t0)

    def synth(self, payload: dict) -> dict:
        text = str(payload.get("text") or "").strip()
        if not text:
            raise ValueError("Breeze TTS 2 requires non-empty `text`")
        prompt_audio = payload.get("prompt_audio")
        prompt_text = payload.get("prompt_text")
        if bool(prompt_audio) != bool(prompt_text):
            raise ValueError(
                "Breeze TTS 2 voice cloning requires both `prompt_audio` and "
                "`prompt_text` (the exact transcript of the reference)"
            )
        if prompt_audio and not os.path.isfile(prompt_audio):
            raise FileNotFoundError(f"prompt_audio not found: {prompt_audio}")
        instruction = payload.get("instruction")
        instruction = instruction.strip() if isinstance(instruction, str) else None

        seed = int(payload.get("seed", 42))
        cfg_scale = float(payload.get("cfg_scale", 1.0))
        if cfg_scale <= 0:
            raise ValueError("cfg_scale must be > 0")

        rid = uuid.uuid4().hex
        request = {"id": rid, "text": text, "speaker": "S0"}
        if instruction:
            request["instruction"] = instruction
        if prompt_audio:
            request["ref_audio_path"] = str(prompt_audio)
            request["ref_text"] = str(prompt_text).strip()
        template = get_template(select_template_name(request))

        t0 = time.time()
        set_all_seeds(seed)
        inputs = prepare_inputs(
            self.tokenizer,
            self.audio_tokenizer,
            self.model,
            [request],
            template,
            guidance_scale=cfg_scale,
            guidance_scale_ref=None,
            guidance_scale_ins=None,
        )
        chunks = [
            np.asarray(chunk.audio).reshape(-1)
            for chunk in self.runtime.iter_audio_chunks(
                inputs, request_id=rid, seed=seed
            )
        ]
        elapsed = time.time() - t0
        audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        if audio.size == 0:
            raise RuntimeError("Breeze TTS 2 produced no audio")
        sample_rate = int(self.runtime.sample_rate)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as output:
            sf.write(output.name, audio, sample_rate, subtype="PCM_16")
            out_path = output.name
        duration = audio.size / float(sample_rate)
        return {
            "audio": out_path,
            "RTF": (elapsed / duration) if duration > 0 else 0.0,
            "template": template.name,
        }


def serve(processor: BreezeProcessor) -> None:
    logger.info("BreezeTTS main.py ready, waiting for requests")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        anchor = line.find("->")
        if anchor == -1:
            print(f"Error: invalid request (no '->'): {line[:80]}", flush=True)
            continue
        prefix = line[: anchor + 2]
        payload = line[anchor + 2 :]
        if payload.strip() == "close":
            continue
        try:
            request = json.loads(payload)
            if not isinstance(request, dict):
                raise TypeError(f"prompt must be a dict, got {type(request).__name__}")
            result = processor.synth(request)
            response = json.dumps(result, ensure_ascii=False)
        except Exception as exc:
            logger.exception("Breeze TTS 2 synthesis failed")
            response = json.dumps(
                {"error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False
            )
        print(prefix + response, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", required=True)
    parser.add_argument("--fast_all", action="store_true", default=False)
    args = parser.parse_args()
    try:
        processor = BreezeProcessor(args.path, args.fast_all)
    except Exception as exc:
        print(
            f"Failed to initialize BreezeProcessor: {exc}",
            file=sys.stderr,
            flush=True,
        )
        raise
    serve(processor)
