import json
import random

import pandas as pd
import pytest

from audio_evals.agg.base import ACC
from audio_evals.dataset.dataset import JsonlFile
from audio_evals.eval_task import EvalTask
from audio_evals.recorder import Recorder
from audio_evals.registry import registry


@pytest.mark.parametrize("two_phase", [False, True])
def test_sampled_events_replay_against_their_source_questions(
    tmp_path, monkeypatch, two_phase
):
    rows = [{"WavPath": f"{i}.wav", "answer": f"answer-{i}"} for i in range(5)]
    data = tmp_path / "questions.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    source = JsonlFile(str(data), "loose-aqa", "answer")
    checkpoint = tmp_path / "full.jsonl"
    checkpoint.write_text(
        "".join(
            json.dumps({"type": "inference", "id": i, "data": {"content": r["answer"]}})
            + "\n"
            for i, r in enumerate(rows)
        )
    )
    # Select the same non-contiguous questions twice, in a non-sorted order.
    monkeypatch.setattr(
        random, "sample", lambda population, k: [population[i] for i in (4, 1)]
    )
    for tag in ("subset", "replay"):
        out = tmp_path / (tag + ".jsonl")
        task = EvalTask(
            source.load_inf_file(str(checkpoint)),
            registry.get_prompt("direct-aqa"),
            None,
            "em",
            [],
            ACC(),
            Recorder(str(out)),
        )
        overall, _, answers = task.run(limit=0, rand_size=2, two_phase=two_phase)
        assert overall["acc(%)"] == 100
        assert answers == ["answer-4", "answer-1"]
        events = [json.loads(line) for line in out.read_text().splitlines()]
        assert {e["id"] for e in events} == {4, 1}
        report = pd.read_excel(out.with_suffix(".xlsx"))
        assert list(zip(report["id"], report["inference"])) == [
            (4, "answer-4"),
            (1, "answer-1"),
        ]
        checkpoint = out
