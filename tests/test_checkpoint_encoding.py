"""UTF-8 checkpoints must work independently of the machine's text encoding."""
import builtins
import json

from audio_evals.dataset.dataset import Dataset
from audio_evals.dataset.resume import ResumeDataset
from audio_evals.recorder import Recorder


class OneRow(Dataset):
    def load(self, limit=0):
        return [{"answer": "世界"}]


def use_legacy_default(monkeypatch, module):
    def open_with_default(path, mode="r", **kwargs):
        if "b" not in mode:
            kwargs.setdefault("encoding", "cp1252")
        return builtins.open(path, mode, **kwargs)

    monkeypatch.setattr(module, "open", open_with_default, raising=False)


def test_recorder_writes_portable_unicode(monkeypatch, tmp_path):
    import audio_evals.recorder as io

    use_legacy_default(monkeypatch, io)
    path = tmp_path / "results.jsonl"
    entry = {"type": "inference", "id": 0, "data": {"content": "世界 🎙"}}
    Recorder(str(path)).add(entry)
    assert json.loads(path.read_text(encoding="utf-8")) == entry


def test_resume_prefers_utf8_over_the_locale(monkeypatch, tmp_path):
    import audio_evals.dataset.resume as io

    use_legacy_default(monkeypatch, io)
    path = tmp_path / "previous.jsonl"
    entry = {"type": "inference", "id": 0, "data": {"content": "café"}}
    path.write_text(json.dumps(entry, ensure_ascii=False) + "\n", encoding="utf-8")
    dataset = ResumeDataset(OneRow("qa", "answer"), str(path))
    assert dataset.load()[0]["eval_info"]["inference"] == entry["data"]

def test_resume_accepts_a_legacy_local_record(monkeypatch, tmp_path):
    import locale

    import audio_evals.dataset.resume as io

    use_legacy_default(monkeypatch, io)
    monkeypatch.setattr(locale, "getpreferredencoding", lambda *args: "cp1252")
    entry = {"type": "eval", "id": 0, "data": {"pred": "café"}}
    path = tmp_path / "legacy.jsonl"
    path.write_text(json.dumps(entry, ensure_ascii=False) + "\n", encoding="cp1252")
    dataset = ResumeDataset(OneRow("qa", "answer"), str(path))
    assert dataset.load()[0]["eval_info"]["eval"] == entry["data"]
