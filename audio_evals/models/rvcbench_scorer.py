"""RVCBench 官方打分器的客户端：起一个 envs/rvcbench 隔离进程，按 JSON 协议问答。

不是被测模型，而是判官——与 models/dnsmos.py、models/utmos.py 同一类角色。
一个进程服务全部 rvcbench-* 评估器（evaluator/rvcbench.py 里按 model_name 缓存
实例），七个指标模型在子进程里各只加载一次。
"""

import json
import logging
import os
import select
import time
import uuid
from typing import Dict

from audio_evals.base import PromptStruct
from audio_evals.constants import DEFAULT_MODEL_PATH
from audio_evals.isolate import isolated
from audio_evals.models.model import OfflineModel

logger = logging.getLogger(__name__)

# 与 main 其他模型一致：权重缓存放在 DEFAULT_MODEL_PATH（init_model/）下；
# 缺失时由隔离进程调用 rvcbench setup-scorers 自动下载，目录结构与官方一致。
DEFAULT_ASSET_DIR = os.path.join(DEFAULT_MODEL_PATH, "rvcbench")
DEFAULT_METRICS = "sim,sva,wer,speechmos,mcd,stoi,emotion"


@isolated("audio_evals/lib/rvcbench/main.py")
class RVCBenchScorer(OfflineModel):
    """prompt 是一个请求 dict（字段见 lib/rvcbench/main.py 模块说明），返回响应 JSON 字符串。"""

    def __init__(
        self,
        asset_dir: str = DEFAULT_ASSET_DIR,
        device: str = "auto",
        metrics: str = DEFAULT_METRICS,
        work_dir: str = "tmp/rvcbench_transform",
        timeout: float = 3600,
        sample_params: Dict = None,
        *args,
        **kwargs,
    ):
        asset_dir = os.path.abspath(os.path.expanduser(asset_dir or DEFAULT_ASSET_DIR))
        self.timeout = float(timeout)
        self.command_args = {
            "asset_dir": asset_dir,
            "device": device,
            "metrics": metrics,
            "work_dir": os.path.abspath(work_dir),
        }
        super().__init__(is_chat=False, sample_params=sample_params)

    def _inference(self, prompt: PromptStruct, **kwargs) -> str:
        if not isinstance(prompt, dict):
            raise TypeError(f"RVCBenchScorer 期望请求 dict，收到 {type(prompt)}")
        if not self.check_process_status():
            raise RuntimeError(
                "rvcbench scorer 子进程已退出: " + getattr(self, "last_exit_output", "")
            )
        prefix = f"{uuid.uuid4()}->"
        # ensure_ascii=False 保留中文文本；json.dumps 会把换行转义，所以一定是单行。
        request = f"{prefix}{json.dumps(prompt, ensure_ascii=False)}\n"

        _, writable, broken = select.select(
            [], [self.process.stdin], [self.process.stdin], 60
        )
        if broken or not writable:
            raise RuntimeError("rvcbench scorer stdin 不可写")
        self.process.stdin.write(request)
        self.process.stdin.flush()

        deadline = time.time() + self.timeout
        while time.time() < deadline:
            if not self.check_process_status():
                raise RuntimeError(
                    "rvcbench scorer 子进程中途退出: "
                    + getattr(self, "last_exit_output", "")
                )
            readable, _, broken = select.select(
                [self.process.stdout, self.process.stderr],
                [],
                [self.process.stdout],
                1.0,
            )
            if broken:
                raise RuntimeError("rvcbench scorer stdout 已断开")
            for stream in readable:
                if stream is self.process.stderr:
                    line = self.process.stderr.readline().rstrip()
                    if line:
                        logger.info("rvcbench scorer stderr: %s", line)
                    continue
                line = self.process.stdout.readline().strip()
                if not line:
                    continue
                if line.startswith(prefix):
                    self.process.stdin.write(f"{prefix}ok\n")
                    self.process.stdin.flush()
                    return line[len(prefix) :]
                if line.startswith("Error:"):
                    raise RuntimeError(f"rvcbench scorer: {line}")
                logger.debug("rvcbench scorer stdout: %s", line)
        raise TimeoutError(
            f"rvcbench scorer 在 {self.timeout:.0f}s 内未返回（请求 {prefix}）"
        )
