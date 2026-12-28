import json
from concurrent.futures import ThreadPoolExecutor

from audio_evals.recorder import Recorder


def test_threaded_appends_keep_every_event_intact(tmp_path):
    target = tmp_path / "events.jsonl"
    recorder = Recorder(str(target))
    events = [{"id": i, "text": "x" * (50 + i % 120) + str(i)} for i in range(512)]
    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(recorder.add, events))
    saved = [json.loads(line) for line in target.read_text().splitlines()]
    assert sorted(saved, key=lambda e: e["id"]) == events
