"""RVCBench 官方打分器的隔离进程（envs/rvcbench）。

把 rvcbench 包（arXiv 2602.00443，pip 名 rvcbench）的七个指标打分器包成一个
常驻子进程，协议与 lib/DNSMOS/main.py 相同：stdin 每行 ``<prefix>-><json>``，
stdout 回 ``<prefix>-><json>``，然后等客户端回 ``<prefix>ok``。

请求 JSON 字段：

    generated   被测音频路径（必填）
    reference   对照录音。sim / sva / emotion 拿它比；mcd / stoi 没给 target 时也用它
    target      同文本录音，mcd / stoi 的对照（可选，默认 = reference）
    text        期望文本，wer 用（可选）
    language    Whisper 语种提示，如 en / zh / fr（可选）
    metrics     本次要算的指标子集（可选，默认进程启动时的 --metrics）
    transform   先对 generated 做的后处理再打分（可选）：
                {"kind": "codec", "codec": "mp3", "bitrate": "64k", "sample_rate": 24000}
                或 {"kind": "narrowband", "sample_rate": 24000}
                与 rvcbench.benchmark.submission.transform_audio 同一套 ffmpeg 参数

响应 JSON：请求的每个指标一个键（sim / sva / wer / speechmos / mcd / stoi /
emotion），外加 transcription（wer）、reference_emotion / generated_emotion
（emotion）、scored_audio（实际送去打分的文件，做过 transform 时是转码后的副本）。

与 ``rvcbench score`` 的关系：同一份打分代码（rvcbench.evaluation.pipeline.ScorerPool
+ scorers/*）、同一套 sha256 锁定的权重，每个指标模型只加载一次。差别只有随机种子：
suite 打分对每条样本按 sample_id 派生种子，这里与 ``rvcbench.metrics`` 一样固定用 42，
只在 Whisper 解码退化到采样时才有影响。

权重位置由 --asset_dir 指定，目录结构与 ``rvcbench setup-scorers`` 的产物一致：
    <asset_dir>/assets/   → RVCBENCH_ASSET_DIR（ECAPA、情感模型、SpeechMOS 源码与权重）
    <asset_dir>/cache/whisper/medium.pt → XDG_CACHE_HOME 下 Whisper 的默认缓存位置
与 main 其他模型一致：权重缺失时首次启动会在隔离环境内调用官方
``rvcbench setup-scorers`` 自动下载（sha256 随包锁定），之后离线加载。
"""

import argparse
import hashlib
import json
import logging
import os
import select
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

DEFAULT_METRICS = "sim,sva,wer,speechmos,mcd,stoi,emotion"
DEFAULT_SEED = 42
_CODECS = {
    "mp3": ("libmp3lame", ".mp3"),
    "aac": ("aac", ".m4a"),
    "opus": ("libopus", ".ogg"),
}

logger = logging.getLogger("rvcbench_scorer")


def configure_environment(asset_dir: Path, offline: bool = True) -> None:
    """必须在 import rvcbench / torch 之前调用：资产目录与离线开关都是读环境变量。"""
    os.environ["RVCBENCH_ASSET_DIR"] = str(asset_dir / "assets")
    os.environ["XDG_CACHE_HOME"] = str(asset_dir / "cache")
    os.environ.setdefault("TORCH_HOME", str(asset_dir / "cache" / "torch"))
    if offline:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


_ASSET_METRICS = {"sim", "sva", "wer", "speechmos", "emotion"}


def _required_assets_missing(asset_dir: Path, metrics: list) -> bool:
    groups = set(metrics)
    assets = asset_dir / "assets"
    if (
        groups & {"sim", "sva"}
        and not (assets / "spkrec-ecapa-voxceleb" / "embedding_model.ckpt").is_file()
    ):
        return True
    if "emotion" in groups:
        if not (assets / "emotion-native" / "model.ckpt").is_file():
            return True
        if not list((assets / "wav2vec2-base").glob("*/pytorch_model.bin")):
            return True
    if "speechmos" in groups and not list(
        (assets / "speechmos").glob("*/utmos22_strong_step7459_v1.pt")
    ):
        return True
    if (
        "wer" in groups
        and not (asset_dir / "cache" / "whisper" / "medium.pt").is_file()
    ):
        return True
    return False


def ensure_assets(asset_dir: Path, metrics: list, attempts: int = 3) -> None:
    """Download official pinned scorer assets when missing (main-style auto setup).

    ``rvcbench setup_scorers`` writes each verified file atomically and skips
    already-present files, so retrying after a transient network failure resumes
    where it left off.
    """
    wanted = [metric for metric in metrics if metric in _ASSET_METRICS]
    if not wanted or not _required_assets_missing(asset_dir, metrics):
        return
    from rvcbench.evaluation.setup import setup_scorers

    logger.info(
        "RVCBench scorer assets missing under %s; downloading via rvcbench setup-scorers",
        asset_dir,
    )
    last_exc = None
    for attempt in range(1, max(1, int(attempts)) + 1):
        try:
            report = setup_scorers(wanted, verify=False)
            logger.info(
                "RVCBench scorer asset setup: %s",
                json.dumps(report, ensure_ascii=False),
            )
            last_exc = None
            break
        except Exception as exc:
            last_exc = exc
            logger.warning(
                "RVCBench scorer asset setup attempt %d/%d failed: %s",
                attempt,
                attempts,
                exc,
            )
            if attempt < attempts:
                time.sleep(2 * attempt)
    if last_exc is not None:
        raise last_exc
    if _required_assets_missing(asset_dir, metrics):
        raise RuntimeError(
            f"RVCBench scorer asset setup incomplete under {asset_dir}; "
            "expected assets/ and cache/whisper/medium.pt"
        )


def ensure_ffmpeg(work_dir: Path) -> str:
    """保证 PATH 上有 ffmpeg：Whisper 读音频、压缩任务转码都靠它。

    评测镜像未必带系统 ffmpeg，退而用 imageio-ffmpeg 自带的静态二进制（含 libmp3lame /
    libopus / aac）。whisper 与 rvcbench 都是按名字 `ffmpeg` 调的，所以做一个同名软链并
    把目录加到 PATH 最前面。
    """
    found = shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg

    exe = Path(imageio_ffmpeg.get_ffmpeg_exe())
    shim_dir = work_dir / "bin"
    shim_dir.mkdir(parents=True, exist_ok=True)
    shim = shim_dir / "ffmpeg"
    if not shim.exists():
        shim.symlink_to(exe)
    os.environ["PATH"] = f"{shim_dir}{os.pathsep}{os.environ.get('PATH', '')}"
    logger.info("system ffmpeg not found; using imageio-ffmpeg binary %s", exe)
    return str(shim)


def transform_audio(
    source: Path, destination: Path, transform: dict, workdir: Path
) -> None:
    """复刻 rvcbench.benchmark.submission.transform_audio：编码一次再解回 16-bit 单声道 WAV。"""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("transform 需要 PATH 上有 ffmpeg")
    rate = str(int(transform.get("sample_rate", 24000)))
    quiet = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    kind = transform.get("kind")
    if kind == "codec":
        encoder, suffix = _CODECS[transform["codec"]]
        intermediate = workdir / (destination.stem + suffix)
        encode = [
            *quiet,
            "-i",
            str(source),
            "-ac",
            "1",
            "-ar",
            rate,
            "-c:a",
            encoder,
            "-b:a",
            str(transform["bitrate"]),
            str(intermediate),
        ]
    elif kind == "narrowband":
        intermediate = workdir / (destination.stem + "_8k.wav")
        encode = [
            *quiet,
            "-i",
            str(source),
            "-ac",
            "1",
            "-af",
            "highpass=f=300,lowpass=f=3400",
            "-ar",
            "8000",
            "-c:a",
            "pcm_s16le",
            str(intermediate),
        ]
    else:
        raise ValueError(f"未知的 transform kind: {kind!r}")
    decode = [
        *quiet,
        "-i",
        str(intermediate),
        "-ac",
        "1",
        "-ar",
        rate,
        "-c:a",
        "pcm_s16le",
        str(destination),
    ]
    try:
        for command in (encode, decode):
            subprocess.run(command, check=True, capture_output=True)
    finally:
        intermediate.unlink(missing_ok=True)


def transformed_copy(generated: Path, transform: dict, work_dir: Path) -> Path:
    """同一份音频 + 同一个 transform 只转码一次；键里带 size/mtime，源文件被覆盖时自动失效。"""
    stat = generated.stat()
    identity = {
        "source": str(generated.resolve()),
        "size": stat.st_size,
        "mtime": int(stat.st_mtime),
        "transform": transform,
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:32]
    destination = work_dir / f"{key}.wav"
    if destination.is_file():
        return destination
    work_dir.mkdir(parents=True, exist_ok=True)
    temporary = work_dir / f".{key}.part.wav"
    transform_audio(generated, temporary, transform, work_dir)
    os.replace(temporary, destination)
    return destination


class Scorer:
    def __init__(
        self, device: str, metrics: list, work_dir: Path, seed: int = DEFAULT_SEED
    ):
        from rvcbench.evaluation.pipeline import ScorerPool
        from rvcbench.metrics import METRICS

        unknown = [m for m in metrics if m not in METRICS]
        if unknown:
            raise ValueError(f"未知指标 {unknown}；可用：{', '.join(METRICS)}")
        self.device = device
        self.default_metrics = list(dict.fromkeys(metrics))
        self.work_dir = work_dir
        self.seed = seed
        self.pool = ScorerPool(device, logger, seed=seed)

    def score(self, request: dict) -> dict:
        from rvcbench.benchmark.artifacts import METRIC_COLUMNS, metric_value_valid
        from rvcbench.evaluation.scorers import ScoreInput
        from rvcbench.metrics import METRICS, _SHARED_MODEL
        from rvcbench.utils.seeding import isolated_seed

        metrics = list(dict.fromkeys(request.get("metrics") or self.default_metrics))
        unknown = [m for m in metrics if m not in METRICS]
        if unknown:
            raise ValueError(f"未知指标 {unknown}")
        generated = Path(str(request["generated"]))
        if not generated.is_file():
            raise FileNotFoundError(f"generated 不存在: {generated}")
        transform = request.get("transform")
        if transform:
            generated = transformed_copy(generated, dict(transform), self.work_dir)
        reference = request.get("reference") or None
        target = request.get("target") or reference
        text = str(request.get("text") or "")
        language = request.get("language") or None

        result = {}
        for group in dict.fromkeys(_SHARED_MODEL.get(m, m) for m in metrics):
            compared = target if group in ("mcd", "stoi") else reference
            if group in ("sim", "emotion", "mcd", "stoi"):
                if not compared:
                    raise ValueError(f"{group} 需要对照录音（reference / target）")
                if not Path(compared).is_file():
                    raise FileNotFoundError(f"对照录音不存在: {compared}")
            if group == "wer" and not text:
                raise ValueError("wer 需要 text")
            score_input = ScoreInput(
                Path(compared) if compared else None, generated, text, language
            )
            with isolated_seed(self.seed, device=self.device):
                values = self.pool.get(group).score(score_input)
            for metric in metrics:
                if _SHARED_MODEL.get(metric, metric) != group:
                    continue
                value = values[METRIC_COLUMNS[metric]]
                if not metric_value_valid(metric, value):
                    raise ValueError(f"{metric} 返回了非法值: {value!r}")
                result[metric] = value if isinstance(value, bool) else float(value)
            if group == "wer":
                result["transcription"] = values.get("predicted_text")
            if group == "emotion":
                result["reference_emotion"] = values.get("reference_emotion")
                result["generated_emotion"] = values.get("generated_emotion")
        result["scored_audio"] = str(generated)
        return result


def resolve_device(device: str) -> str:
    if device and device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def serve(scorer: Scorer) -> None:
    print("rvcbench scorer ready. Waiting for input...", flush=True)
    while True:
        try:
            line = input()
        except EOFError:
            print("Error:Input stream closed. Exiting.", flush=True)
            return
        anchor = line.find("->")
        if anchor == -1:
            print(
                f"Error: Invalid input format. Expected 'prefix->json', got '{line}'",
                file=sys.stderr,
                flush=True,
            )
            continue
        prefix = line[:anchor].strip() + "->"
        payload = line[anchor + 2 :].strip()
        try:
            request = json.loads(payload)
            response = {"ok": True, **scorer.score(request)}
        except Exception as exc:  # 单条失败不能拖死进程，错误原样交给客户端
            traceback.print_exc()
            response = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        encoded = json.dumps(response, ensure_ascii=False)
        expected_ack = f"{prefix}ok"
        deadline = 60
        acknowledged = False
        while deadline > 0 and not acknowledged:
            print(f"{prefix}{encoded}", flush=True)
            readable, _, broken = select.select([sys.stdin], [], [sys.stdin], 1.0)
            deadline -= 1
            if broken:
                print(
                    f"Error: stdin broken while waiting for ack for {prefix}",
                    file=sys.stderr,
                    flush=True,
                )
                break
            if readable:
                if sys.stdin.readline().strip() == expected_ack:
                    acknowledged = True
        if not acknowledged:
            print(
                f"Warning: no ack for {prefix} within timeout",
                file=sys.stderr,
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--asset_dir",
        required=True,
        help="含 assets/ 与 cache/whisper/medium.pt 的目录",
    )
    parser.add_argument(
        "--device", default="auto", help="cpu / cuda / cuda:0；auto 表示有卡就用卡"
    )
    parser.add_argument(
        "--metrics", default=DEFAULT_METRICS, help="逗号分隔的默认指标集"
    )
    parser.add_argument(
        "--work_dir",
        default="tmp/rvcbench_transform",
        help="transform 转码副本的落盘目录",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--self_test",
        default="",
        help="给一个 wav 路径，用它同时当 generated 与 reference 跑一遍全部指标后退出",
    )
    args = parser.parse_args()

    logging.basicConfig(
        stream=sys.stderr,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    asset_dir = Path(args.asset_dir).expanduser().resolve()
    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    configure_environment(
        asset_dir, offline=not _required_assets_missing(asset_dir, metrics)
    )
    try:
        ensure_assets(asset_dir, metrics)
    except Exception as exc:
        traceback.print_exc()
        print(
            f"Failed to prepare rvcbench scorer assets under {asset_dir}: {exc}\n"
            "Run `rvcbench setup-scorers` in the isolated env or point asset_dir to an existing copy.",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(1)
    configure_environment(asset_dir, offline=True)
    work_dir = Path(args.work_dir).resolve()
    try:
        logger.info("ffmpeg: %s", ensure_ffmpeg(work_dir))
    except Exception as exc:  # 没有 ffmpeg 只影响 wer 与 transform，其余指标照算
        logger.warning(
            "no ffmpeg available (%s); wer and transform requests will fail", exc
        )

    try:
        scorer = Scorer(resolve_device(args.device), metrics, work_dir, seed=args.seed)
    except Exception as exc:
        traceback.print_exc()
        print(
            f"Failed to initialize rvcbench scorer: {exc}", file=sys.stderr, flush=True
        )
        sys.exit(1)

    if args.self_test:
        request = {
            "generated": args.self_test,
            "reference": args.self_test,
            "text": "self test",
            "language": "en",
        }
        print(json.dumps(scorer.score(request), ensure_ascii=False, indent=2))
        return
    serve(scorer)


if __name__ == "__main__":
    main()
