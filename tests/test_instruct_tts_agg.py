from audio_evals.agg.instruct_tts_eval import InstructTTSEvalAgg


def scored(kind, score):
    return {"instruction_type": kind, "gemini_score": score}


def test_macro_average_preserves_observed_failures_and_skips_missing_types():
    rows = [scored("APS", 1), scored("APS", None), scored("DSD", 0)]
    result = InstructTTSEvalAgg()(rows)

    assert result["AVG(%)"] == 50.0
    assert result["APS_valid"] == result["APS_null"] == 1
    assert result["DSD(%)"] == 0.0
    assert "RP(%)" not in result


def test_macro_average_uses_only_types_with_valid_judgments():
    rows = [scored("APS", 1), scored("DSD", 0), scored("RP", None)]
    result = InstructTTSEvalAgg()(rows)

    assert result["AVG(%)"] == 50.0
    assert result["RP(%)"] == 0.0
    assert result["RP_valid"] == 0
    assert result["RP_null"] == 1


def test_no_macro_average_without_any_valid_judgments():
    rows = [scored(kind, None) for kind in ("APS", "DSD", "RP")]
    result = InstructTTSEvalAgg()(rows)

    assert "AVG(%)" not in result
    assert all(result[f"{kind}_null"] == 1 for kind in ("APS", "DSD", "RP"))
