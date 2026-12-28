import json
import sys

import pytest

from audio_evals import main


@pytest.mark.parametrize("two_phase", [False, True])
def test_cli_score_artifacts(tmp_path, monkeypatch, two_phase):
    monkeypatch.chdir(tmp_path)
    rows = tmp_path / "rows.jsonl"
    rows.write_text('{"WavPath":"one.wav","answer":"one"}\n', encoding="utf-8")
    inference = tmp_path / "input.jsonl"
    cached = {"type": "inference", "id": 0, "data": {"content": "one"}}
    inference.write_text(json.dumps(cached) + "\n", encoding="utf-8")
    monkeypatch.setattr(
        main.registry,
        "_dataset",
        {
            "tiny": {
                "cls": "audio_evals.dataset.dataset.JsonlFile",
                "args": {
                    "f_name": str(rows),
                    "default_task": "digit",
                    "ref_col": "answer",
                },
            },
        },
    )
    output = tmp_path / "scores.jsonl"
    args = [
        "ultraeval-audio",
        "--dataset",
        "tiny",
        "--model",
        "unused",
        "--inf_file",
        str(inference),
        "--save",
        str(output),
    ]
    if two_phase:
        args.append("--two_phase")
    monkeypatch.setattr(sys, "argv", args)
    main.main()
    events = [json.loads(line) for line in output.read_text().splitlines()]
    assert [e["data"]["match"] for e in events if e["type"] == "eval"] == [1]
    with (tmp_path / "scores-overall.json").open(encoding="utf-8") as stream:
        scores = json.load(stream)
    assert scores["acc(%)"] == 100.0
    assert scores["fail_rate(%d)"] == 0.0
    if two_phase:
        assert scores["inference_fail_count"] == scores["eval_fail_count"] == 0
