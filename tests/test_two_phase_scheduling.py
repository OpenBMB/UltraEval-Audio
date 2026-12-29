"""The two-phase runner must not share a non-reentrant evaluator across workers."""

import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from audio_evals.eval_task import EvalTask
from audio_evals.registry import registry


@pytest.mark.parametrize("workers", [1, 4])
def test_two_phase_can_serialize_only_the_judge(monkeypatch, tmp_path, workers):
    # The barrier requires every prediction to be running concurrently.
    group = threading.Barrier(workers)
    values = [str(i) for i in range(workers)]
    dataset = SimpleNamespace(
        ref_col="answer",
        load=lambda limit: [{"answer": value} for value in values],
    )
    predictor = Mock()
    predictor.inference.side_effect = lambda value: (group.wait(timeout=5), value)[1]
    judge_lock = threading.Lock()
    overlap = threading.Event()
    first = True

    def judge(pred, ref, **kwargs):
        nonlocal first
        if not judge_lock.acquire(blocking=False):
            overlap.set()
            raise RuntimeError("evaluator cannot process concurrent calls")
        try:
            if first and workers > 1:
                first = False
                overlap.wait(timeout=0.5)
            return {"match": int(pred == ref)}
        finally:
            judge_lock.release()

    monkeypatch.setattr(registry, "get_evaluator", lambda name: judge)
    # Keep the test scoped to scheduling, not workbook serialization or I/O.
    monkeypatch.setattr("audio_evals.eval_task.merge_data4view", Mock(return_value=None))
    task = EvalTask(
        dataset,
        SimpleNamespace(load=lambda answer: answer),
        predictor,
        "judge",
        [],
        lambda rows: {"judged": len(rows)},
        Mock(name=str(tmp_path / "o.jsonl")),
    )
    task.recorder.name = str(tmp_path / "o.jsonl")
    report, scores, answers = task.run_two_phase(max_workers=workers, eval_workers=1)
    assert report["inference_fail_count"] == 0
    assert not overlap.is_set()
    assert report["eval_fail_count"] == 0
    assert scores == [{"match": 1}] * workers
    assert answers == values


def test_parallel_judging_remains_the_two_phase_default(monkeypatch):
    barrier = threading.Barrier(2)
    dataset = SimpleNamespace(
        ref_col="answer",
        load=lambda limit: [{"answer": v} for v in ("a", "b")],
    )

    def judge(pred, ref, **kwargs):
        barrier.wait(timeout=5)
        return {"match": int(pred == ref)}

    monkeypatch.setattr(registry, "get_evaluator", lambda name: judge)
    monkeypatch.setattr("audio_evals.eval_task.merge_data4view", Mock(return_value=None))
    recorder = Mock()
    recorder.name = "result.jsonl"
    predictor = Mock()
    predictor.inference.side_effect = lambda value: value
    task = EvalTask(
        dataset,
        SimpleNamespace(load=lambda answer: answer),
        predictor,
        "judge",
        [],
        lambda rows: {},
        recorder,
    )
    report, _, answers = task.run_two_phase(max_workers=2)
    assert report["eval_fail_count"] == 0
    assert answers == ["a", "b"]


@pytest.mark.parametrize(
    "extra, valid",
    [
        (["--two_phase", "--eval_workers", "1"], True),
        (["--eval_workers", "1"], False),
        (["--two_phase", "--eval_workers", "0"], False),
    ],
)
def test_cli_judge_workers(monkeypatch, extra, valid):
    from audio_evals.main import get_args

    monkeypatch.setattr(
        sys, "argv", ["main", "--dataset", "ds", "--model", "model", *extra]
    )
    if valid:
        assert get_args().eval_workers == 1
    else:
        with pytest.raises(SystemExit) as error:
            get_args()
        assert error.value.code == 2
