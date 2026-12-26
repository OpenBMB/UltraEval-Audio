from pathlib import Path
import os

from datasets import Dataset
import pytest
import soundfile as sf

from audio_evals.dataset.huggingface import load_audio_hf_dataset


@pytest.mark.parametrize("new_workdir", [False, True], ids=["missing-file", "new-workdir"])
def test_cached_paths_still_point_to_real_audio(tmp_path, monkeypatch, new_workdir):
    source = tmp_path / "source"
    levels = [0.25, -0.5]
    Dataset.from_dict({
        "audio": [{"array": [level] * 8, "sampling_rate": 8000} for level in levels]
    }).save_to_disk(source)
    monkeypatch.chdir(tmp_path)

    def paths():
        return [Path(row["WavPath"]) for row in load_audio_hf_dataset("speech", local_path=str(source))]

    first = paths()
    # A warm map should leave existing files untouched.
    stamp = 1600000000000000000
    for path in first:
        os.utime(path, ns=(stamp, stamp))
    assert paths() == first
    assert all(path.stat().st_mtime_ns == stamp for path in first)

    if new_workdir:
        second = tmp_path / "second"
        second.mkdir()
        monkeypatch.chdir(second)
    else:
        first[0].unlink()
    current = paths()
    assert current == first
    for path, level in zip(current, levels):
        assert path.is_file()
        samples, rate = sf.read(path)
        assert rate == 8000
        assert samples.tolist() == [level] * 8
    if not new_workdir:
        assert first[1].stat().st_mtime_ns == stamp
