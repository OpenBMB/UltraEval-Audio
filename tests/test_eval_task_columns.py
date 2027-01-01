import json
from types import SimpleNamespace

import pytest

from audio_evals.agg.base import PracticeWER
from audio_evals.eval_task import EvalTask
from audio_evals.process.base import ContentExtract
from audio_evals.prompt.base import Prompt
from audio_evals.recorder import Recorder
from audio_evals.registry import registry


@pytest.mark.parametrize("two_phase", [False, True])
@pytest.mark.parametrize(
    "ref_col, extra",
    [
        ("ref", {}),
        ("text", {"pred": "old answer"}),
        ("text", {"idx": 42}),
        ("text", {}),
    ],
)
def test_dataset_columns_do_not_shadow_evaluation_arguments(
    tmp_path, monkeypatch, two_phase, ref_col, extra
):
    rows = []
    pairs = [("blue sky", "blue sea"), ("good day", "good day")]
    for i, (ref, pred) in enumerate(pairs):
        rows.append(
            {
                "WavPath": f"{i}.wav",
                ref_col: ref,
                **extra,
                "eval_info": {"inference": {"content": json.dumps({"content": pred})}},
            }
        )

    dataset = SimpleNamespace(ref_col=ref_col, load=lambda limit: rows)
    monkeypatch.setattr("audio_evals.eval_task.merge_data4view", lambda *a, **kw: None)
    task = EvalTask(
        dataset,
        registry.get_prompt("asr"),
        None,
        "wer",
        [ContentExtract()],
        PracticeWER(),
        Recorder(str(tmp_path / "results.jsonl")),
    )
    report, scores, answers = task.run(max_workers=2, two_phase=two_phase)

    assert report["fail_rate(%d)"] == 0
    assert report["wer(%)"] == 25
    assert [score["ref"] for score in scores] == ["blue sky", "good day"]
    assert answers == ["blue sea", "good day"]


@pytest.mark.parametrize("two_phase", [False, True])
def test_prompt_and_evaluator_keep_source_metadata(tmp_path, monkeypatch, two_phase):
    row = {
        "idx": 42,
        "prompt": "question",
        "reference": "target",
        "pred": "prior",
        "ref": "other",
    }
    dataset = SimpleNamespace(ref_col="reference", load=lambda limit: [row])
    predictor = SimpleNamespace(inference=lambda prompt: prompt)

    def judge(pred, ref, **metadata):
        return {"pred": pred, "ref": ref, **metadata}

    monkeypatch.setattr(registry, "get_evaluator", lambda name: judge)
    monkeypatch.setattr("audio_evals.eval_task.merge_data4view", lambda *a, **kw: None)
    task = EvalTask(
        dataset,
        Prompt("{{prompt}} {{idx}} {{pred}} {{ref}}"),
        predictor,
        "judge",
        [],
        lambda scores: {},
        Recorder(str(tmp_path / "results.jsonl")),
    )
    _, scores, _ = task.run(two_phase=two_phase)

    assert scores == [dict(row, pred="question 42 prior other", ref="target")]
