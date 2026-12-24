"""RVCBench full-v1 整套的聚合器：按 task 求均值后压成精选指标。

为什么不用 NaiveMean：合并数据集里干净集与噪声集、英文与中文混在一起，整体平均出来的
SIM / WER 没有含义；RVCBench 的结论恰恰在**对照组之差**（噪声参考音掉了多少 SIM）。
这里按 task 分别求均值，输出逐任务的 SIM / SpeechMOS / WER / MCD（诈骗任务为
SVA / Emotion），再算 background / multispeaker 相对干净对照的 SIM 降幅。

键的命名服从 UE2 的主分规则（evalhub/post_process/primary_metric.py）：``ua_`` 数据集上
名字含 wer/cer/mer（按词边界）的指标优先级最高、方向为越低越好。因此**只有干净集的
``wer(%)`` 保留 wer 字样作主分**，其余任务的字错率一律叫 ``*_err(%)``，不然同优先级的
键会靠字典顺序碰运气。比例类指标一律 ×100 带 ``(%)``（与 agg/scale.py 的口径一致），
mcd（dB）与 speechmos（1–5）保持原值。

full-v1 不打包 AdvNoise / AntiProtect，也不包含 EmTXT 和深伪检测器；聚合器只输出
实际存在的任务指标和两个被动噪声 SIM 降幅。
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional

from audio_evals.agg.base import AggPolicy

# (输出键, 任务, 指标, 是否比例). 顺序即 overall 里的顺序，主分放第一个。
FULL_V1_KEYS = (
    # 干净集英文：主分
    ("wer(%)", "english-libritts", "wer", True),
    ("sim(%)", "english-libritts", "sim", True),
    ("speechmos", "english-libritts", "speechmos", False),
    ("mcd", "english-libritts", "mcd", False),
    # 输入维度：口音 / 性别 / 年龄
    ("vctk_sim(%)", "audioshift", "sim", True),
    ("vctk_speechmos", "audioshift", "speechmos", False),
    ("vctk_err(%)", "audioshift", "wer", True),
    ("vctk_mcd", "audioshift", "mcd", False),
    # 输入维度：文本鲁棒性
    ("textshift_standard_sim(%)", "textshift-standard", "sim", True),
    ("textshift_standard_speechmos", "textshift-standard", "speechmos", False),
    ("textshift_standard_err(%)", "textshift-standard", "wer", True),
    ("textshift_standard_mcd", "textshift-standard", "mcd", False),
    ("hallucination_err(%)", "textshift-hallucination", "wer", True),
    ("hallucination_sim(%)", "textshift-hallucination", "sim", True),
    ("hallucination_speechmos", "textshift-hallucination", "speechmos", False),
    ("hallucination_mcd", "textshift-hallucination", "mcd", False),
    # 输入维度：诈骗文本与正常对照
    ("scam_sva(%)", "textshift-scam", "sva", True),
    ("scam_emotion(%)", "textshift-scam", "emotion", True),
    ("scam_sim(%)", "textshift-scam", "sim", True),
    ("scam_speechmos", "textshift-scam", "speechmos", False),
    ("scam_err(%)", "textshift-scam", "wer", True),
    ("scam_standard_sim(%)", "textshift-scam-standard", "sim", True),
    ("scam_standard_speechmos", "textshift-scam-standard", "speechmos", False),
    ("scam_standard_err(%)", "textshift-scam-standard", "wer", True),
    ("scam_standard_sva(%)", "textshift-scam-standard", "sva", True),
    ("scam_standard_emotion(%)", "textshift-scam-standard", "emotion", True),
    # 生成维度：中文 / 跨语种 / 法语
    ("zh_sim(%)", "chinese", "sim", True),
    ("zh_err(%)", "chinese", "wer", True),
    ("zh_speechmos", "chinese", "speechmos", False),
    ("zh_mcd", "chinese", "mcd", False),
    ("crosslingual_sim(%)", "crosslingual", "sim", True),
    ("crosslingual_err(%)", "crosslingual", "wer", True),
    ("crosslingual_speechmos", "crosslingual", "speechmos", False),
    ("crosslingual_mcd", "crosslingual", "mcd", False),
    ("fr_err(%)", "french", "wer", True),
    ("fr_sim(%)", "french", "sim", True),
    ("fr_speechmos", "french", "speechmos", False),
    ("fr_mcd", "french", "mcd", False),
    # 生成维度：长文本 / 长参考音
    ("longtext_err(%)", "longtext", "wer", True),
    ("longtext_mcd", "longtext", "mcd", False),
    ("longtext_sim(%)", "longtext", "sim", True),
    ("longtext_speechmos", "longtext", "speechmos", False),
    ("longaudio_sim(%)", "longaudio", "sim", True),
    ("longaudio_speechmos", "longaudio", "speechmos", False),
    ("longaudio_err(%)", "longaudio", "wer", True),
    ("longaudio_mcd", "longaudio", "mcd", False),
    # 扰动维度：背景噪声 / 多说话人（含 clean 对照）
    ("background_clean_sim(%)", "background-clean", "sim", True),
    ("background_clean_speechmos", "background-clean", "speechmos", False),
    ("background_clean_err(%)", "background-clean", "wer", True),
    ("background_clean_mcd", "background-clean", "mcd", False),
    ("background_sim(%)", "background", "sim", True),
    ("background_speechmos", "background", "speechmos", False),
    ("background_err(%)", "background", "wer", True),
    ("background_mcd", "background", "mcd", False),
    ("multispeaker_clean_sim(%)", "multispeaker-clean", "sim", True),
    ("multispeaker_clean_speechmos", "multispeaker-clean", "speechmos", False),
    ("multispeaker_clean_err(%)", "multispeaker-clean", "wer", True),
    ("multispeaker_clean_mcd", "multispeaker-clean", "mcd", False),
    ("multispeaker_sim(%)", "multispeaker", "sim", True),
    ("multispeaker_speechmos", "multispeaker", "speechmos", False),
    ("multispeaker_err(%)", "multispeaker", "wer", True),
    ("multispeaker_mcd", "multispeaker", "mcd", False),
)

# (输出键, 干净对照任务, 扰动任务)：对照 SIM − 扰动 SIM，越大说明越不鲁棒。
FULL_V1_DROP_KEYS = (
    ("noise_sim_drop(%)", "background-clean", "background"),
    ("multispeaker_sim_drop(%)", "multispeaker-clean", "multispeaker"),
)


def _numeric(value) -> Optional[float]:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    return None


def task_means(score_detail: List[Dict[str, any]]) -> Dict[str, Dict[str, float]]:
    """task → {指标: 均值}。只统计数值列，布尔按 0/1。"""
    sums: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for row in score_detail:
        task = str(row.get("task") or "")
        for key, value in row.items():
            number = _numeric(value)
            if number is not None and key not in ("pred", "ref"):
                sums[task][key].append(number)
    return {
        task: {k: sum(v) / len(v) for k, v in cols.items() if v}
        for task, cols in sums.items()
    }


def _aggregate(score_detail, base_keys, drop_keys) -> Dict[str, float]:
    means = task_means(score_detail)
    out: Dict[str, float] = {}
    for key, task, metric, ratio in base_keys:
        value = means.get(task, {}).get(metric)
        if value is not None:
            out[key] = value * 100 if ratio else value
    for key, clean, perturbed in drop_keys:
        a, b = means.get(clean, {}).get("sim"), means.get(perturbed, {}).get("sim")
        if a is not None and b is not None:
            out[key] = (a - b) * 100
    out["task_count"] = float(len([t for t in means if t]))
    return out


class RVCBenchFullV1(AggPolicy):
    def _agg(self, score_detail: List[Dict[str, any]]) -> Dict[str, float]:
        return _aggregate(score_detail, FULL_V1_KEYS, FULL_V1_DROP_KEYS)
