"""Local split selection and audio export (no hub connection needed)."""
from pathlib import Path

from datasets import Dataset, DatasetDict
import pytest
import soundfile as sf

from audio_evals.dataset import huggingface as loader


def _split(label, sample):
    return Dataset.from_dict({
        "utterance": [label],
        "audio": [{"array": [sample] * 8, "sampling_rate": 8000}],
    })


@pytest.fixture
def split_dir(tmp_path, monkeypatch):
    source = tmp_path / "source"
    DatasetDict({"dev": _split("first", 0.25), "test": _split("second", -0.5)}).save_to_disk(source)
    monkeypatch.chdir(tmp_path)
    # Fail fast if a split tries to reopen the entire DatasetDict.
    read = loader.load_from_disk
    calls = []

    def read_once(path):
        assert not calls, "reopened DatasetDict instead of selecting a split"
        calls.append(path)
        return read(path)

    monkeypatch.setattr(loader, "load_from_disk", read_once)
    return str(source)


@pytest.mark.parametrize("selected,expected", [
    ("test", [("test", "second", -0.5)]),
    ("", [("dev", "first", 0.25), ("test", "second", -0.5)]),
])
def test_saved_splits_materialize_distinct_audio(split_dir, selected, expected):
    dataset = loader.Huggingface(
        "speech", "asr", "text", subset="clean", split=selected,
        local_path=split_dir, col_aliases={"utterance": "text"},
    )
    rows = dataset.load()
    assert len(rows) == len(expected)
    for row, (name, text, value) in zip(rows, expected):
        assert row["text"] == text
        assert Path(row["WavPath"]) == Path("raw") / "speech" / "clean" / name / "0.wav"
        samples, rate = sf.read(row["WavPath"])
        assert rate == 8000
        assert samples.tolist() == [value] * 8


def test_missing_saved_split_is_not_silently_replaced(split_dir):
    with pytest.raises(KeyError, match="absent"):
        loader.load_audio_hf_dataset("speech", split="absent", local_path=split_dir)
