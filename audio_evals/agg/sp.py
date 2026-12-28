from typing import Dict, List
from audio_evals.agg.base import AggPolicy
from audio_evals.agg.scale import scaled_name_and_factor
from audio_evals.lib.wer import compute_wer
import numpy as np


class PracticeWERFilter(AggPolicy):
    def __init__(self, need_score_col: List[str] = None, lang: str = "13a"):
        super().__init__(need_score_col)
        self.lang = lang

    def _agg(self, score_detail: List[Dict[str, any]]) -> Dict[str, float]:
        label_wer = "cer%" if "cer%" in score_detail[0] else "wer%"
        score_detail = [item for item in score_detail if item[label_wer] < 100]
        predl, refl = [str(item["pred"]) for item in score_detail], [
            str(item["ref"]) for item in score_detail
        ]
        predl, refl = [item.lower() for item in predl], [item.lower() for item in refl]
        return {"wer(%)": compute_wer(refl, predl, self.lang) * 100}


class WeightedAverage(AggPolicy):
    def __init__(self, weight_col: str, need_score_col: List[str] = None):
        super().__init__(need_score_col)
        self.weight_col = weight_col

    def _agg(self, score_detail: List[Dict[str, any]]) -> Dict[str, float]:
        res = {}
        columns = self.need_score_col or dict.fromkeys(
            key
            for row in score_detail
            for key, value in row.items()
            if key != self.weight_col and isinstance(value, (int, float))
        )
        for item in columns:
            # A missing score must also remove its weight from this metric.
            pairs = [
                (row[item], row[self.weight_col])
                for row in score_detail
                if row.get(item) is not None
            ]
            if not pairs:
                continue
            values, weights = zip(*pairs)
            name, factor = scaled_name_and_factor(item)
            res[name] = float(np.average(values, weights=weights) * factor)
        return res
