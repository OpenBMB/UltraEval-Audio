import pytest
from datasets import Dataset, DatasetDict

from audio_evals.dataset import huggingface as hf


@pytest.mark.parametrize(
    "limit, expected",
    [(1, [0]), (3, [0, 1, 2]), (4, [0, 1, 2, 3]), (8, [0, 1, 2, 3]), (0, [0, 1, 2, 3])],
)
def test_limit_bounds_materialization_across_splits(monkeypatch, tmp_path, limit, expected):
    parts = DatasetDict(
        {"dev": Dataset.from_dict({"id": [0, 1]}),
         "test": Dataset.from_dict({"id": [2, 3]})}
    )
    opened, exported = [], []

    def load_dataset(**kwargs):
        split = kwargs.get("split")
        opened.append(split)
        return parts[split] if split else parts

    def save_audio_to_local(dataset, path):
        exported.extend(dataset["id"])
        return dataset

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(hf, "load_dataset", load_dataset)
    monkeypatch.setattr(hf, "save_audio_to_local", save_audio_to_local)
    rows = hf.Huggingface("speech", "asr", "id").load(limit)

    assert [r["id"] for r in rows] == expected
    assert exported == expected
    if limit == 1:
        assert "test" not in opened
