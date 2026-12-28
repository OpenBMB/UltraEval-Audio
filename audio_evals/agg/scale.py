"""聚合层的量纲规则：哪些指标不是比例、不能乘 100 标成百分号。

NaiveMean / WeightedAverage 历史上把所有「名字里没有 %」的数值列一律 ×100 再
加 ``(%)`` 后缀——对 wer / speaker_sim 这类 0~1 比例是对的，但 MOS 类打分
（UTMOS、DNSMOS 的 OVRL/SIG/BAK/P808_MOS/P_*，1~5 分）和计数类（word_count）
也被一起乘了，看板上出现过 ``OVRL(%) = 330.9`` 这种读数。

判定顺序：
1. 名字里已带 % → 原样平均；
2. 命中 ABSOLUTE_SCALE_KEYS（大小写不敏感，允许后缀如 ``utmos_en``）→
   原样平均、不改名；
3. 其余 → ×100 并加 ``(%)``。
"""

# 保持原始量纲的指标名（前缀匹配，大小写不敏感）。
ABSOLUTE_SCALE_KEYS = (
    # UTMOS（1~5）
    "utmos",
    # Ming-Freeform 语义编辑：MAE-D 是两条 DNSMOS OVRL 的差值（0~1），
    # dnsmos_ovrl_edited/source 是 1~5 的 DNSMOS 绝对值，都不是比例。
    "mae_d",
    "dnsmos",
    # DNSMOS P.835 / P.808 / 个性化版本（1~5）
    "ovrl",
    "sig",
    "bak",
    "p808_mos",
    "p_sig",
    "p_bak",
    "p_ovrl",
    # 计数 / 置信度
    "word_count",
    "emotion_score",
    # RVCBench（evaluator/rvcbench.py）：UTMOS22 的 1~5 分与梅尔倒谱失真（dB）。
    # 压缩任务写成 speechmos_<后缀> / mcd_<后缀>，靠下面的前缀匹配一并命中。
    "speechmos",
    "mcd",
    # LLM judge ratings: VoiceBenchQaOpenEvaluator (1~5) and ChatbotEvaluator (1~10).
    "gpt_rating",
    "geval",
)


def is_absolute_scale(name: str) -> bool:
    """该列是否保持原始量纲（不 ×100、不加 % 后缀）。"""
    key = str(name).strip().lower()
    for k in ABSOLUTE_SCALE_KEYS:
        if key == k or key.startswith(k + "_") or key.startswith(k + "("):
            return True
    return False


def scaled_name_and_factor(name: str):
    """返回聚合后该列应使用的名字和乘数。"""
    if "%" in str(name) or is_absolute_scale(name):
        return str(name), 1.0
    return f"{name}(%)", 100.0
