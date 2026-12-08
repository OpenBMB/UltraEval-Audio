"""Fish Audio Drama 3 的隔离子进程（envs/fishaudio_drama3）。

走 main 风格的简单 JSON-lines 协议：

- 请求 ``<uuid>->{...}``
- 成功 ``<uuid>->{"audio": "<绝对路径>", "RTF": x}``
- 失败 ``<uuid>->{"error": "<原因>"}``

推理直接用 fish-speech 3.0 自带的 Drama 3 路径（``init_model`` 识别 Drama 3
checkpoint 后返回 ``FishOmniModel``，``generate_long`` 自动分派到
``generate_long_drama3``）；源码放在 ``third_party/fish-speech``，**不 pip
安装**——它的 pyproject 把 pyaudio / kui / modelscope 等服务端依赖都钉死了，
容器离线装不齐，而推理只需要 torch / transformers / tokenizers / dac 那一小撮
（见同目录 requirements.txt）。

两种输入模式：

1. TTS / 克隆（默认）：``text`` + ``prompt_audio``/``prompt_text``，走
   ``generate_long`` 的 Drama 3 分支（分块、历史回填、CUDA graph 复用都由
   fish-speech 管）。
2. **Infilling 语音编辑**（Ming-Freeform 语义编辑路线）：``text``（完整
   目标文本）+ ``source_audio`` + ``window_start``/``window_end``（秒）。
   按技术报告附录 B Figure 14 的 FIM 格式构建 prompt：整段源音频**先整体
   编码成 token**，再按窗口边界切出 prefix/suffix 两段 token（而不是先切
   波形再分别编码——后者会在两侧引入独立的 codec 边界效应），模型只生成
   窗口内的新 token，最后 prefix+新 token+suffix **整段一起解码**（论文
   §5.5 口径：decoded whole, without pasting the source recording back）。
   时长提示 ``[audio tokens: N]`` 是可选条件信号，按「窗口文本 token 占
   源转写 token 的比例 × 源音频总帧数」估算，给模型长度先验。
"""

import argparse
import json
import logging
import math
import os
import sys
import tempfile
import time

# 先于 torch/transformers 等重 import 吐一行：GPFS 上冷启动 import 可能要几分钟，
# 没有这行的话主进程只看到一片沉默，分不清是在加载还是已经卡死。
print("[FishDrama3] subprocess started, importing deps...", file=sys.stderr, flush=True)

FISH_SPEECH_ROOT = os.path.join(os.getcwd(), "third_party", "fish-speech")
if os.path.isdir(FISH_SPEECH_ROOT):
    sys.path.insert(0, FISH_SPEECH_ROOT)

import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from fish_speech.models.text2semantic.errors import InvalidInputError  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.generate import (  # noqa: E402
    DRAMA3_DEFAULT_MAX_NEW_TOKENS,
    DRAMA3_MAX_PROMPT_ROWS,
    Drama3DecodeGraphs,
    generate_drama3,
    validate_drama3_text,
    with_speaker_tag,
)
from fish_speech.models.text2semantic.fish_omni.model import FishOmniModel  # noqa: E402
from fish_speech.models.text2semantic.inference import (  # noqa: E402
    decode_to_audio,
    encode_audio,
    generate_long,
    init_model,
    load_codec_model,
    resolve_codec_path,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("fish_drama3")


# Drama 3 技术报告附录 B：infilling 的 system 指令「shown exactly as used」，
# 逐字照抄（长行折行只是排版）。改动这里等于换了一个没训练过的任务指令。
DRAMA3_INFILL_SYSTEM = (
    "fill in the missing part of the speech; the suffix follows <|fim_suffix|> "
    "and the prefix follows <|fim_prefix|>"
)
DRAMA3_INFILL_GENERATION_START = "<|im_start|>assistant\n<|voice|>"
DRAMA3_INFILL_MESSAGE_END = "<|im_end|>\n"


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x20000 <= code <= 0x2A6DF
        or 0x2A700 <= code <= 0x2B73F
        or 0x2A740 <= code <= 0x2B81F
        or 0x2B820 <= code <= 0x2CEAF
        or 0xF900 <= code <= 0xFAFF
    )


def _count_tokens(text: str) -> int:
    """粗分词计数，规则与 tools/compute_ming_edit_windows.py 一致。

    只用于可选时长提示的**比例估计**（中文按字、拉丁/数字按词），不需要
    与对齐器的 word_list 逐项对齐，因此不做成共享模块——把 tools/ 拉进
    lib 的 import 闭包不值得。
    """
    count = 0
    for seg in text.split():
        k = 0
        while k < len(seg):
            ch = seg[k]
            if _is_cjk_char(ch):
                count += 1
                k += 1
            elif ch.isalnum() or ch == "'":
                m = k
                while m < len(seg) and (seg[m].isalnum() or seg[m] == "'"):
                    m += 1
                count += 1
                k = m
            else:
                k += 1
    return count


def build_drama3_infill_prompt(
    text: str,
    tokenizer,
    config,
    suffix_codes,
    prefix_codes,
    hint_frames=None,
) -> torch.Tensor:
    """按 Figure 14 构建 infilling prompt 的行序列。

    行编码与 fish-speech 的 ``build_drama3_prompt`` 完全一致：文本行
    ``[token, 0, ..., 0]``，音频行 ``[c0+semantic_start, c0..cN-1]``；每个
    字面量单独 tokenize（拼接会改变接缝处的 id）。suffix 在前、prefix 在后
    （FIM 的 suffix-prefix-middle 次序，prefix 紧邻待生成的音频，模型从它
    接续）。窗口贴着句首/句尾时对应侧没有音频 token，只保留标记本身。
    """
    num_codebooks = config.audio_decoder.num_codebooks
    codebook_size = config.audio_decoder.vocab_size
    for token, expected in (
        ("<|semantic:0|>", config.semantic_start_token_id),
        (f"<|semantic:{codebook_size - 1}|>", config.semantic_end_token_id),
        ("<|im_end|>", config.eos_token_id),
    ):
        if tokenizer.token_to_id(token) != expected:
            raise ValueError(f"tokenizer/config mismatch for {token}")
    # FIM 标记必须整 token 存在（Qwen 系词表自带）；不存在说明这份 checkpoint
    # 没按论文口径训练过 infilling，直接说清楚而不是生成一段乱码。
    for token in ("<|fim_suffix|>", "<|fim_prefix|>"):
        if len(tokenizer.encode(token).ids) != 1:
            raise InvalidInputError(
                f"tokenizer has no single-token {token}; infilling unsupported"
            )

    validate_drama3_text(text, "text")
    if hint_frames is not None:
        if not (isinstance(hint_frames, int) and hint_frames >= 1):
            raise InvalidInputError(
                f"hint_frames must be a positive int, got {hint_frames!r}"
            )

    def check_codes(codes, location: str) -> None:
        if (
            codes.dtype.is_floating_point
            or codes.dtype == torch.bool
            or codes.ndim != 2
            or codes.shape[0] != num_codebooks
            or codes.shape[1] == 0
        ):
            raise InvalidInputError(
                f"{location}: codes must be integer [{num_codebooks}, frames >= 1]; "
                f"got {codes.dtype} {tuple(codes.shape)}"
            )
        if codes.min() < 0 or codes.max() >= codebook_size:
            raise InvalidInputError(
                f"{location}: codes must be in [0, {codebook_size})"
            )

    user_text = with_speaker_tag(text)
    if hint_frames is not None:
        # 论文图 14 的写法：目标文本之后跟可选时长提示（新片段的帧数）。
        user_text = f"{user_text} [audio tokens: {hint_frames}]"

    segments = [
        "<|im_start|>system\n",
        DRAMA3_INFILL_SYSTEM,
        DRAMA3_INFILL_MESSAGE_END,
        "<|im_start|>user\n",
        user_text,
        "\n<|fim_suffix|>",
    ]
    if suffix_codes is not None and suffix_codes.numel():
        check_codes(suffix_codes, "suffix")
        segments.append(suffix_codes)
    segments.append("<|fim_prefix|>")
    if prefix_codes is not None and prefix_codes.numel():
        check_codes(prefix_codes, "prefix")
        segments.append(prefix_codes)
    segments.append(DRAMA3_INFILL_MESSAGE_END)
    segments.append(DRAMA3_INFILL_GENERATION_START)

    rows = []
    for segment in segments:
        if isinstance(segment, str):
            ids = torch.tensor(tokenizer.encode(segment).ids, dtype=torch.long)
            text_rows = torch.zeros((len(ids), 1 + num_codebooks), dtype=torch.long)
            text_rows[:, 0] = ids
            rows.append(text_rows)
        else:
            codes = segment.to(device="cpu", dtype=torch.long)
            main = codes[:1] + config.semantic_start_token_id
            rows.append(torch.cat((main, codes)).T)
    rows = torch.cat(rows)
    if len(rows) > DRAMA3_MAX_PROMPT_ROWS:
        raise InvalidInputError(
            f"prompt has {len(rows)} rows; at most {DRAMA3_MAX_PROMPT_ROWS}"
        )
    return rows


class Drama3Processor:
    def __init__(self, path: str, device: str):
        t0 = time.time()
        logger.info("Loading Fish Audio Drama 3 from %s on %s", path, device)
        # precision 只对 S2 路径生效；Drama 3 由 resolve_drama3_dtype 自己定
        # （SM80+ 用 bf16，FP8 专家在 SM89+ 上保持 FP8）。
        model, _ = init_model(path, device, torch.bfloat16, compile=False)
        if not isinstance(model, FishOmniModel):
            raise RuntimeError(
                f"{path} 不是 Drama 3 checkpoint（init_model 没有返回 FishOmniModel），"
                "S2-Pro 请用 fishaudio_s2 条目"
            )
        self.model = model
        # codec 跟 tower 同卡、同 dtype（与 fish-speech CLI 一致）。
        self.codec_device = str(model.device)
        codec_path = str(resolve_codec_path(path))
        self.codec = load_codec_model(codec_path, self.codec_device, model.dtype)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        logger.info("Drama 3 loaded in %.1fs (codec %s)", time.time() - t0, codec_path)

    @staticmethod
    def _parse_sampling(sp: dict):
        sp = dict(sp or {})
        return {
            "max_new_tokens": int(sp.get("max_new_tokens", 0)),
            "top_p": float(sp.get("top_p", 0.7)),
            "top_k": int(sp.get("top_k", 30)),
            "temperature": float(sp.get("temperature", 0.7)),
            "seed": sp.get("seed"),
        }

    @staticmethod
    def _apply_seed(seed) -> None:
        if seed is not None:
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed(int(seed))

    def synth(self, payload: dict) -> dict:
        # infilling 模式由窗口字段触发；普通 TTS/克隆路径保持原样。
        if "window_start" in payload or "window_end" in payload:
            return self.synth_infill(payload)

        text = str(payload.get("text") or "").strip()
        if not text:
            raise ValueError("Drama 3 requires non-empty `text`")
        prompt_audio = payload.get("prompt_audio")
        prompt_text = payload.get("prompt_text")
        if bool(prompt_audio) != bool(prompt_text):
            # 只给音频不给文本会退化成「随机音色」，分数看着合法其实没在克隆。
            raise ValueError(
                "Drama 3 voice cloning requires both `prompt_audio` and `prompt_text`"
            )
        if prompt_audio and not os.path.isfile(prompt_audio):
            raise FileNotFoundError(f"prompt_audio not found: {prompt_audio}")

        sp = self._parse_sampling(payload)
        self._apply_seed(sp["seed"])

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.time()

        prompt_tokens = None
        prompt_texts = None
        if prompt_audio:
            prompt_tokens = [
                encode_audio(prompt_audio, self.codec, self.codec_device).cpu()
            ]
            prompt_texts = [str(prompt_text)]

        generator = generate_long(
            model=self.model,
            device=self.codec_device,
            decode_one_token=None,  # Drama 3 路径不用
            text=text,
            num_samples=1,
            max_new_tokens=sp["max_new_tokens"],
            top_p=sp["top_p"],
            top_k=sp["top_k"],
            temperature=sp["temperature"],
            compile=False,
            prompt_text=prompt_texts,
            prompt_tokens=prompt_tokens,
            single_chunk=bool(payload.get("single_chunk", False)),
        )
        codes = [r.codes for r in generator if r.action == "sample"]
        if not codes:
            raise RuntimeError("Drama 3 returned no audio codes (EOS before any frame)")
        merged = torch.cat(codes, dim=1)
        audio = decode_to_audio(merged.to(self.codec_device), self.codec)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.time() - t0

        audio_np = audio.float().cpu().numpy()
        if audio_np.ndim > 1:
            audio_np = audio_np.reshape(-1)
        if audio_np.size == 0:
            raise RuntimeError("Drama 3 decoded an empty waveform")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as output:
            sf.write(output.name, audio_np, self.codec.sample_rate)
            out_path = output.name
        duration = audio_np.size / float(self.codec.sample_rate)
        return {
            "audio": out_path,
            "RTF": (elapsed / duration) if duration > 0 else 0.0,
        }

    def synth_infill(self, payload: dict) -> dict:
        """Ming infilling：源音频 token 按窗口切分，只生成窗口，整段解码。"""
        text = str(payload.get("text") or "").strip()
        if not text:
            raise ValueError(
                "Drama 3 infilling requires non-empty `text` (full target text)"
            )
        source_audio = payload.get("source_audio") or payload.get("prompt_audio")
        if not isinstance(source_audio, str) or not source_audio.strip():
            raise ValueError("Drama 3 infilling requires `source_audio`")
        if not os.path.isfile(source_audio):
            raise FileNotFoundError(f"source_audio not found: {source_audio}")
        try:
            window_start = float(payload["window_start"])
            window_end = float(payload["window_end"])
        except (KeyError, TypeError, ValueError):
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

        sp = self._parse_sampling(payload)
        self._apply_seed(sp["seed"])

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.time()

        # 1) 整段源音频一次性编码，再按窗口边界切 token：两侧 token 流保持
        #    同一次编码的连续性（论文口径「audio tokens of the source before
        #    and after the window」），避免分别编码引入的边界效应。
        codes = encode_audio(source_audio, self.codec, self.codec_device).cpu()
        total_frames = int(codes.shape[1])
        if total_frames == 0:
            raise RuntimeError(f"source audio encoded to 0 frames: {source_audio}")
        info = sf.info(source_audio)
        duration = info.frames / float(info.samplerate)
        if duration <= 0:
            raise RuntimeError(
                f"source audio has non-positive duration: {source_audio}"
            )
        fps = total_frames / duration
        i0 = min(total_frames, max(0, round(window_start * fps)))
        i1 = min(total_frames, max(i0, round(window_end * fps)))
        prefix_codes = codes[:, :i0].contiguous()
        suffix_codes = codes[:, i1:].contiguous()

        # 2) 可选时长提示：窗口文本 token / 源转写 token × 源音频总帧数。
        #    用源录音自身的语速做比例估计，说话快慢天然抵消；删减任务的
        #    window_text 就是窗口里保留的那个不变词，比例≈它自己的时长。
        window_text = str(payload.get("window_text") or "").strip()
        source_text = str(payload.get("source_text") or "").strip()
        hint_frames = None
        if window_text and source_text:
            n_source = _count_tokens(source_text)
            if n_source > 0:
                hint_frames = max(
                    1, round(total_frames * _count_tokens(window_text) / n_source)
                )

        prompt_rows = build_drama3_infill_prompt(
            text=text,
            tokenizer=self.model.tokenizer,
            config=self.model.config,
            suffix_codes=suffix_codes,
            prefix_codes=prefix_codes,
            hint_frames=hint_frames,
        )

        # 3) 生成窗口内的新帧。max_new_tokens<=0 时用单次生成的默认上限
        #    2048 帧（与 fish-speech single_chunk 同语义；窗口通常远短于此）。
        capacity = Drama3DecodeGraphs.graph_capacity(self.model)
        limit = capacity - len(prompt_rows)
        if limit < 1:
            raise InvalidInputError(
                f"prompt has {len(prompt_rows)} rows; no room left to generate"
            )
        requested = sp["max_new_tokens"] or DRAMA3_DEFAULT_MAX_NEW_TOKENS
        budget = min(requested, limit)
        frames, finish_reason = generate_drama3(
            self.model,
            prompt_rows,
            max_new_tokens=budget,
            temperature=sp["temperature"],
            top_k=sp["top_k"],
            top_p=sp["top_p"],
        )
        if finish_reason != "eos":
            logger.warning(
                "infilling reached max_new_tokens before EOS; window audio may be truncated"
            )
        if len(frames) == 0:
            raise RuntimeError("Drama 3 infilling emitted EOS before any audio frame")
        generated = frames[:, 1:].T.contiguous()

        # 4) prefix + 新 token + suffix 整段解码（不是把源录音贴回去）。
        merged = torch.cat([prefix_codes, generated, suffix_codes], dim=1)
        audio = decode_to_audio(merged.to(self.codec_device), self.codec)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.time() - t0

        audio_np = audio.float().cpu().numpy()
        if audio_np.ndim > 1:
            audio_np = audio_np.reshape(-1)
        if audio_np.size == 0:
            raise RuntimeError("Drama 3 infilling decoded an empty waveform")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as output:
            sf.write(output.name, audio_np, self.codec.sample_rate)
            out_path = output.name
        out_duration = audio_np.size / float(self.codec.sample_rate)
        logger.info(
            "infilling: source %d frames, window [%d, %d), generated %d frames "
            "(hint %s, finish %s), output %.2fs",
            total_frames,
            i0,
            i1,
            int(generated.shape[1]),
            hint_frames,
            finish_reason,
            out_duration,
        )
        return {
            "audio": out_path,
            "RTF": (elapsed / out_duration) if out_duration > 0 else 0.0,
            "infill": {
                "source_frames": total_frames,
                "prefix_frames": i0,
                "suffix_frames": total_frames - i1,
                "generated_frames": int(generated.shape[1]),
                "hint_frames": hint_frames,
                "finish_reason": finish_reason,
            },
        }


def serve(processor: Drama3Processor) -> None:
    logger.info("FishDrama3 main.py ready, waiting for requests")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        anchor = line.find("->")
        if anchor == -1:
            print(f"Error: invalid request (no '->'): {line[:80]}", flush=True)
            continue
        prefix = line[: anchor + 2]
        body = line[anchor + 2 :]
        if body.strip() == "close":
            continue
        try:
            request = json.loads(body)
            if not isinstance(request, dict):
                raise TypeError(f"prompt must be a dict, got {type(request).__name__}")
            result = processor.synth(request)
            response = json.dumps(result, ensure_ascii=False)
        except Exception as exc:
            logger.exception("Drama 3 synthesis failed")
            response = json.dumps(
                {"error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False
            )
        print(prefix + response, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", required=True, help="Drama 3 checkpoint directory")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    try:
        proc = Drama3Processor(args.path, args.device)
    except Exception as exc:
        print(
            f"Failed to initialize Drama3Processor: {exc}", file=sys.stderr, flush=True
        )
        raise
    serve(proc)
