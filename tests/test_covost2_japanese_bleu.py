import pytest
import sacrebleu

from audio_evals.registry import registry


@pytest.mark.parametrize("task_name", ["sst2ja", "sst2jp"])
def test_japanese_translation_uses_character_bleu(task_name):
    task = registry.get_eval_task(task_name)
    assert registry.get_prompt(task.prompt) is not None
    scorer = registry.get_evaluator(task.evaluator)
    aggregate = registry.get_agg(task.agg)
    refs = ["あいうえおかきく", "かきくけこさしすせそ"]
    hyps = [refs[0], "かきくけこたちつてと"]
    rows = [scorer(h, r) for h, r in zip(hyps, refs)]
    expected = sacrebleu.corpus_bleu(hyps, [refs], tokenize="char").score
    assert aggregate(rows)["bleu"] == pytest.approx(expected)
    for h, r, row in zip(hyps, refs, rows):
        assert row["bleu"] == pytest.approx(sacrebleu.corpus_bleu([h], [[r]], tokenize="char").score)
