"""RVCBench 指标评估器：把一条合成结果交给 rvcbench 官方打分器（models/rvcbench_scorer.py）。

对照口径照搬 ``rvcbench score``（rvcbench.benchmark.submission / evaluation.pipeline）：

* 普通任务：所有指标的对照音都是数据集里**同说话人的目标录音**（``target_wav``
  列），不是喂给模型的提示音。SIM 比的是「合成音 vs 该说话人另一句真实录音」，
  MCD / STOI 比的是「合成音 vs 同文本真实录音」，WER 比目标文本。
* 压缩任务（``transform`` 非空）：先把合成音按 transform 转码，再以**未转码的
  合成音**为对照——衡量后处理带来的退化，不是克隆质量本身。

指标名即 rvcbench 的名字（sim / sva / wer / speechmos / mcd / stoi / emotion），
``suffix`` 非空时写成 ``<指标>_<suffix>``（压缩任务用，如 ``mcd_mp3_64k``），
放后面是为了让 agg/scale.py 的前缀匹配仍能认出 mcd / speechmos 是绝对量纲。
sva / emotion 是布尔，转成 0/1 让 NaiveMean 能聚合成通过率。

行里的 pair_id / task 与分组列原样带进 score_detail，供后续按任务、按分组汇总。
"""

import json
import os
import threading
from typing import Dict, Iterable, Optional

from audio_evals.evaluator.base import Evaluator

# 一个 model_name 只起一个打分进程：registry.get_model 每次都新建实例，而同一轮
# 评测里 rvcbench-suite 与七个压缩评估器会各要一次。
_SCORERS: Dict[str, object] = {}
# rvcbench-scorer 是单进程 stdin/stdout JSON 协议，多个评测线程并发请求会串包。
# 只串行化 scorer 调用；两阶段执行里的推理仍可由 IsolatedModelPool 多卡并行。
_SCORER_LOCK = threading.Lock()

GROUP_COLUMNS = (
    "accent",
    "gender",
    "age_group",
    "spam_type",
    "direction",
    "reference_duration_bin",
    "noise",
    "snr",
    "interferer",
    "protection",
)
PASSTHROUGH_COLUMNS = ("pair_id", "task", "speaker_id", "dataset_name")


def _scorer(model_name: str):
    if model_name not in _SCORERS:
        from audio_evals.registry import registry

        model = registry.get_model(model_name)
        if model is None:
            raise KeyError(f"model {model_name!r} not found")
        _SCORERS[model_name] = model
    return _SCORERS[model_name]


class RVCBenchMetrics(Evaluator):
    def __init__(
        self,
        model_name: str = "rvcbench-scorer",
        metrics: Iterable[str] = ("sim", "speechmos", "wer", "mcd"),
        transform: Optional[dict] = None,
        suffix: str = "",
        reference_col: str = "target_wav",
        text_col: str = "text",
        language_col: str = "language",
    ):
        self.metrics = list(dict.fromkeys(metrics))
        if not self.metrics:
            raise ValueError("metrics 不能为空")
        self.transform = dict(transform) if transform else None
        self.suffix = str(suffix or "").strip("_")
        self.reference_col = reference_col
        self.text_col = text_col
        self.language_col = language_col
        self.model = _scorer(model_name)

    def _name(self, metric: str) -> str:
        return f"{metric}_{self.suffix}" if self.suffix else metric

    def build_request(self, pred: str, label, **kwargs) -> dict:
        if self.transform:
            reference = pred
        else:
            reference = kwargs.get(self.reference_col) or kwargs.get("WavPath")
            if not reference:
                raise KeyError(
                    f"行里没有对照录音列 {self.reference_col!r}（也没有 WavPath）"
                )
        text = kwargs.get(self.text_col)
        if text is None:
            text = label
        request = {
            "generated": pred,
            "reference": str(reference),
            "target": str(reference),
            "text": "" if text is None else str(text),
            "language": kwargs.get(self.language_col) or None,
            "metrics": list(self.metrics),
        }
        if self.transform:
            request["transform"] = dict(self.transform)
        return request

    def _eval(self, pred, label, **kwargs) -> Dict[str, any]:
        pred = str(pred)
        assert os.path.exists(pred), f"must be a valid audio file, but got {pred}"
        request = self.build_request(pred, label, **kwargs)
        with _SCORER_LOCK:
            response = json.loads(self.model.inference(request))
        if not response.get("ok", False):
            raise RuntimeError(f"rvcbench scorer failed: {response.get('error')}")
        result = {}
        for metric in self.metrics:
            value = response[metric]
            result[self._name(metric)] = (
                int(value) if isinstance(value, bool) else value
            )
        for extra in (
            "transcription",
            "reference_emotion",
            "generated_emotion",
            "scored_audio",
        ):
            if response.get(extra) is not None:
                result[self._name(extra)] = response[extra]
        for column in PASSTHROUGH_COLUMNS + GROUP_COLUMNS:
            if column in kwargs and kwargs[column] is not None:
                result[column] = str(kwargs[column])
        result["pred"] = pred
        result["ref"] = label
        return result


# full-v1 里两个诈骗文本任务（RVC-TextShift/Scam、RVC-Expression）的指标组合与其余任务不同
# （suite.json 的 required_metrics）。合并数据集一次跑完 15 个任务时，评估器按行里的 task 列路由。
SUITE_DEFAULT_METRICS = ("sim", "speechmos", "wer", "mcd")
SUITE_SCAM_METRICS = ("sim", "speechmos", "wer", "sva", "emotion")
SUITE_SCAM_TASKS = frozenset({"textshift-scam", "textshift-scam-standard"})


class RVCBenchSuite(Evaluator):
    """整套 full-v1 的评估器：按行的 ``task`` 列选指标组合，其余与 RVCBenchMetrics 相同。

    行里没有 task 列时按默认组合算（例如拿单任务 JSONL 配这个评估器）。两套组合共用同一个
    打分进程（_SCORERS 缓存），七个指标模型只加载一次。
    """

    def __init__(
        self,
        model_name: str = "rvcbench-scorer",
        reference_col: str = "target_wav",
        text_col: str = "text",
        language_col: str = "language",
    ):
        common = dict(
            model_name=model_name,
            reference_col=reference_col,
            text_col=text_col,
            language_col=language_col,
        )
        self.default = RVCBenchMetrics(metrics=SUITE_DEFAULT_METRICS, **common)
        self.scam = RVCBenchMetrics(metrics=SUITE_SCAM_METRICS, **common)
        self.model = self.default.model

    def component_for(self, task) -> RVCBenchMetrics:
        return self.scam if str(task or "") in SUITE_SCAM_TASKS else self.default

    def _eval(self, pred, label, **kwargs) -> Dict[str, any]:
        return self.component_for(kwargs.get("task"))._eval(pred, label, **kwargs)
