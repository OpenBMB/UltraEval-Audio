from audio_evals.agg.base import AggPolicy


class IFEvalAgg(AggPolicy):
    """Prompt accuracy counts prompts; instruction accuracy counts individual checks."""

    def _agg(self, score_detail):
        if not score_detail:
            return {}
        if any("instruction_count" not in row for row in score_detail):
            raise ValueError(
                "IFEval judgments lack instruction counts. Use --inf_file on the "
                "old results to re-score saved predictions without model inference."
            )
        checks = sum(row["instruction_count"] for row in score_detail)
        result = {}
        for mode in ("strict", "loose"):
            prompt = f"{mode}_prompt"
            instruction = f"{mode}_instruction"
            result[f"{prompt}(%)"] = (
                100 * sum(row[prompt] for row in score_detail) / len(score_detail)
            )
            result[f"{instruction}(%)"] = 100 * sum(
                row[instruction] * row["instruction_count"] for row in score_detail
            ) / checks
        return result
