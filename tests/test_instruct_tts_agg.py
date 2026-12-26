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
