import json

import pytest

from audio_evals.dataset.dataset import JsonlFile


@pytest.fixture
def checkpoint(tmp_path):
    source = tmp_path / "rows.jsonl"
    source.write_text('{"answer":"first"}\n{"answer":"second"}\n', encoding="utf-8")
    dataset = JsonlFile(str(source), default_task="test", ref_col="answer")
    path = tmp_path / "run.jsonl"
    # In a multi-worker run, a later row may finish before the first one.
    with path.open("w", encoding="utf-8") as stream:
        for idx in (1, 0):
            for kind, data in (
                ("prompt", {"content": f"prompt {idx}"}),
                ("inference", {"content": f"output {idx}"}),
                ("eval", {"match": 1 - idx}),
            ):
                print(json.dumps({"id": idx, "type": kind, "data": data}), file=stream)
    return dataset, str(path)


@pytest.mark.parametrize("mode", ["resume_from", "load_inf_file"])
def test_replay_uncapped_checkpoint(checkpoint, mode):
    dataset, path = checkpoint
    rows = getattr(dataset, mode)(path).load()
    assert [r["eval_info"]["inference"]["content"] for r in rows] == [
        "output 0",
        "output 1",
    ]
    if mode == "resume_from":
        assert [r["eval_info"]["eval"]["match"] for r in rows] == [1, 0]
    else:
        assert all("eval" not in r["eval_info"] for r in rows)


@pytest.mark.parametrize("mode", ["resume_from", "load_inf_file"])
def test_replay_checkpoint_on_shorter_prefix(checkpoint, mode):
    dataset, path = checkpoint
    rows = getattr(dataset, mode)(path).load(limit=1)
    assert len(rows) == 1
    assert rows[0]["answer"] == "first"
    info = rows[0]["eval_info"]
    assert info["inference"] == {"content": "output 0"}
    if mode == "resume_from":
        assert info["eval"] == {"match": 1}
    else:
        assert "eval" not in info
