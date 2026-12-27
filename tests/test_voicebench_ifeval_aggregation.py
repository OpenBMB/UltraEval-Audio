import pytest

from audio_evals.registry import registry


def score(task, pred, constraints):
    scorer = registry.get_evaluator(task.evaluator)
    return scorer(pred, "sample prompt",
                  instruction_id_list=constraints, kwargs=[{} for _ in constraints])


def test_instruction_scores_count_checks_instead_of_prompts():
    task = registry.get_eval_task("voice_bench_ifeval")
    punctuation = "punctuation:no_comma"
    quoted = "startend:quotation"
    rows = [score(task, "yes", [punctuation]),
            score(task, 'one,two', [punctuation, quoted])]
    result = registry.get_agg(task.agg)(rows)
    for mode in ("strict", "loose"):
        assert result[f"{mode}_prompt(%)"] == pytest.approx(50.0)
        assert result[f"{mode}_instruction(%)"] == pytest.approx(100 / 3)


def test_loose_and_strict_keep_their_own_pass_counts():
    task = registry.get_eval_task("voice_bench_ifeval")
    rows = [score(task, "yes", ["punctuation:no_comma"]),
            score(task, 'intro,\n"yes"', ["punctuation:no_comma", "startend:quotation"])]
    result = registry.get_agg(task.agg)(rows)
    assert result["strict_prompt(%)"] == 50
    assert result["strict_instruction(%)"] == pytest.approx(100 / 3)
    assert result["loose_prompt(%)"] == result["loose_instruction(%)"] == 100


def test_legacy_scores_need_fresh_judgments_not_a_new_model_run():
    task = registry.get_eval_task("voice_bench_ifeval")
    aggregate = registry.get_agg(task.agg)
    assert aggregate([]) == {}
    old = {"strict_prompt": 1, "strict_instruction": 1, "loose_prompt": 1, "loose_instruction": 1}
    assert "--inf_file" in aggregate([old])["error"]
