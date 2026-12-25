"""RVCBench full-v1 接入测试：gzip 清单、行数、注册表和聚合口径。"""

from __future__ import annotations

import gzip
import importlib.util
import json
import os
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parent.parent


def _suite_dir() -> Path:
    from audio_evals.dataset.rvcbench_full import find_suite_dir

    try:
        return find_suite_dir()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))


EXPECTED_COUNTS = {
    "audioshift": 2000,
    "textshift-standard": 200,
    "textshift-hallucination": 200,
    "textshift-scam": 200,
    "textshift-scam-standard": 100,
    "english-libritts": 2000,
    "chinese": 1998,
    "crosslingual": 650,
    "french": 2000,
    "longtext": 20,
    "longaudio": 156,
    "background-clean": 800,
    "background": 800,
    "multispeaker-clean": 800,
    "multispeaker": 800,
}


def _load_scorer_main():
    path = REPO / "audio_evals" / "lib" / "rvcbench" / "main.py"
    spec = importlib.util.spec_from_file_location("rvcbench_scorer_main", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_manifest_counts_and_suite_shape():
    suite_dir = _suite_dir()
    suite = json.loads((suite_dir / "suite.json").read_text(encoding="utf-8"))
    assert suite["suite"] == "full-v1"
    assert suite["leaderboard"] is False
    manifest_tasks = [task for task in suite["tasks"] if "manifest" in task]
    derived_tasks = [task for task in suite["tasks"] if task.get("derived_from")]
    assert len(manifest_tasks) == 15
    assert len(derived_tasks) == 7
    counts = {}
    for task in manifest_tasks:
        with gzip.open(suite_dir / task["manifest"], "rt", encoding="utf-8") as handle:
            counts[task["task"]] = len(json.load(handle))
        assert task["manifest"].endswith(".json.gz")
    assert counts == EXPECTED_COUNTS
    assert sum(counts.values()) == 12724


def test_full_v1_registry_matches_suite():
    suite_dir = _suite_dir()
    suite = json.loads((suite_dir / "suite.json").read_text(encoding="utf-8"))
    datasets_text = (REPO / "registry" / "dataset" / "rvcbench.yaml").read_text(
        encoding="utf-8"
    )
    datasets = yaml.safe_load(datasets_text)
    tasks = yaml.safe_load(
        (REPO / "registry" / "eval_task" / "rvcbench.yaml").read_text(encoding="utf-8")
    )
    evaluators = yaml.safe_load(
        (REPO / "registry" / "evaluator" / "rvcbench.yaml").read_text(encoding="utf-8")
    )
    aggs = yaml.safe_load(
        (REPO / "registry" / "agg" / "rvcbench.yaml").read_text(encoding="utf-8")
    )
    models = yaml.safe_load(
        (REPO / "registry" / "model" / "rvcbench.yaml").read_text(encoding="utf-8")
    )

    assert "/user/" not in datasets_text

    for task in (task for task in suite["tasks"] if "manifest" in task):
        name = "rvcbench_full_v1_" + task["task"].replace("-", "_")
        assert name in datasets
        dataset = datasets[name]
        assert dataset["class"] == "audio_evals.dataset.rvcbench_full.RVCBenchFull"
        assert dataset["args"]["default_task"] == name
        assert dataset["args"]["name"] == "Nanboy/RVCBench"
        assert dataset["args"]["suite_task"] == task["task"]
        assert dataset["args"]["ref_col"] == "text"
        assert "f_name" not in dataset["args"]
        assert name in tasks
        args = tasks[name]["args"]
        assert args["dataset"] == name
        assert args["prompt"] == "voice-clone"
        assert args["post_process"] == ["extract_audio"]
        assert args["agg"] == "mean"
        evaluator = args["evaluator"]
        assert evaluator in evaluators
        required = list(
            task.get("required_metrics") or suite["evaluation"]["required_metrics"]
        )
        assert evaluators[evaluator]["args"]["metrics"] == required

    merged_dataset = datasets["rvcbench_full_v1"]["args"]
    assert merged_dataset["name"] == "Nanboy/RVCBench"
    assert merged_dataset["suite_task"] == "all"
    assert "f_name" not in merged_dataset
    merged = tasks["rvcbench_full_v1"]["args"]
    assert merged["evaluator"] == "rvcbench-suite"
    assert merged["agg"] == "rvcbench-full-v1"
    assert (
        aggs["rvcbench-full-v1"]["class"] == "audio_evals.agg.rvcbench.RVCBenchFullV1"
    )

    derived = [task for task in suite["tasks"] if task.get("derived_from")]
    compression = tasks["rvcbench_full_v1_compression"]["args"]
    assert compression["evaluator"] == "rvcbench-compression"
    assert compression["agg"] == "mean"
    components = evaluators["rvcbench-compression"]["args"]["components"]
    assert components == [f"rvcbench-{task['task']}" for task in derived]
    assert all(component in evaluators for component in components)
    assert (
        datasets["rvcbench_full_v1_compression"]["args"]["suite_task"]
        == datasets["rvcbench_full_v1_audioshift"]["args"]["suite_task"]
    )

    scorer = models["rvcbench-scorer"]["args"]
    assert scorer["asset_dir"] == "init_model/rvcbench"
    assert scorer["env_path"] == "envs/rvcbench"
    assert scorer["requirements_path"] == "audio_evals/lib/rvcbench/requirements.txt"


def _make_synthetic_suite(tmp_path: Path):
    """Create a tiny full-v1 suite + audio mirror and matching frozen selection."""
    import hashlib

    def digest(value):
        return hashlib.sha256(
            json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()

    mirror = tmp_path / "mirror"
    audio_files = {
        "audios/1/p1.wav": b"prompt-1",
        "audios/1/t1.wav": b"target-1",
        "audios/1/p2.wav": b"prompt-2",
        "audios/1/t2.wav": b"target-2",
    }
    hashes = {}
    for relative, content in audio_files.items():
        path = mirror / "Libritts" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        hashes[relative] = hashlib.sha256(content).hexdigest()

    manifest = [
        {
            "dataset_name": "LibriTTS",
            "split": "default",
            "manifest_variant": "speaker",
            "pair_id": "LibriTTS-1-000001",
            "speaker_id": "1",
            "prompt_file_name": "audios/1/p1.wav",
            "target_file_name": "audios/1/t1.wav",
            "prompt_text": "hello",
            "target_text": "world",
            "prompt_language": "EN",
            "target_language": "EN",
            "source_index": 0,
            "gender": "F",
        },
        {
            "dataset_name": "LibriTTS",
            "split": "default",
            "manifest_variant": "speaker",
            "pair_id": "LibriTTS-1-000002",
            "speaker_id": "1",
            "prompt_file_name": "audios/1/p2.wav",
            "target_file_name": "audios/1/t2.wav",
            "prompt_text": "again",
            "target_text": "there",
            "prompt_language": "EN",
            "target_language": "EN",
            "source_index": 1,
            "gender": "M",
        },
    ]
    fingerprint_fields = (
        "sample_id",
        "prompt_sha256",
        "target_sha256",
        "prompt_text",
        "target_text",
        "prompt_language",
        "target_language",
        "source_index",
    )
    samples = []
    for row in manifest:
        identity = {
            key: str(row.get(key) or "") for key in ("dataset_name", "split", "pair_id")
        }
        identity["speaker_id"] = str(row["speaker_id"])
        identity["manifest_variant"] = str(row["manifest_variant"])
        samples.append(
            {
                "sample_id": digest(identity),
                "pair_id": row["pair_id"],
                "speaker_id": row["speaker_id"],
                "target_text": row["target_text"],
                "prompt_text": row["prompt_text"],
                "language": row["target_language"],
                "prompt_language": row["prompt_language"],
                "target_language": row["target_language"],
                "source_index": row["source_index"],
                "manifest_variant": row["manifest_variant"],
                "prompt_sha256": hashes[row["prompt_file_name"]],
                "target_sha256": hashes[row["target_file_name"]],
            }
        )
    selection = {
        "schema_version": 1,
        "selection": "all_pairs_v1",
        "input_fingerprint": digest(
            [{key: sample[key] for key in fingerprint_fields} for sample in samples]
        ),
        "samples": samples,
    }
    suite_dir = tmp_path / "suite"
    suite_dir.mkdir()
    (suite_dir / "suite.json").write_text(
        json.dumps(
            {
                "suite": "full-v1",
                "hf_revision": "rev-abc",
                "evaluation": {"required_metrics": ["sim", "speechmos", "wer", "mcd"]},
                "tasks": [
                    {
                        "task": "english-libritts",
                        "manifest": "english-libritts.metadata.json",
                        "selection": "english-libritts.selection.json",
                        "hf_config_name": "Libritts",
                        "group_by": ["gender"],
                    }
                ],
            }
        )
    )
    (suite_dir / "english-libritts.metadata.json").write_text(json.dumps(manifest))
    (suite_dir / "english-libritts.selection.json").write_text(json.dumps(selection))
    return suite_dir, mirror


def test_find_suite_dir_auto_downloads_wheel(monkeypatch, tmp_path: Path):
    import subprocess
    import zipfile

    import audio_evals.dataset.rvcbench_full as dataset_module

    monkeypatch.setattr(
        dataset_module, "DEFAULT_MODEL_PATH", str(tmp_path / "init_model")
    )
    monkeypatch.setattr(dataset_module.importlib.util, "find_spec", lambda name: None)
    monkeypatch.delenv("RVCBENCH_SUITE_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        dest = Path(cmd[cmd.index("--dest") + 1])
        wheel = dest / "rvcbench-2.2.1-py3-none-any.whl"
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr(
                "rvcbench/suites/full_v1/suite.json",
                json.dumps({"suite": "full-v1", "tasks": []}),
            )
            archive.writestr(
                "rvcbench/suites/full_v1/english-libritts.metadata.json", "[]"
            )
            archive.writestr("rvcbench/other.py", "# ignored")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(dataset_module.subprocess, "run", fake_run)
    suite_dir = dataset_module.find_suite_dir()
    expected = tmp_path / "init_model" / "rvcbench" / "suites" / "full_v1"
    assert suite_dir == expected
    assert (suite_dir / "suite.json").is_file()
    assert not (suite_dir.parents[2] / "other.py").exists()
    assert len(calls) == 1
    assert "--no-deps" in calls[0]
    assert "rvcbench==2.2.1" in calls[0]
    # The extracted cache is reused on the next call.
    assert dataset_module.find_suite_dir() == expected
    assert len(calls) == 1


def test_rvcbench_full_dataset_snapshot_download(monkeypatch, tmp_path: Path):
    import audio_evals.dataset.rvcbench_full as dataset_module

    suite_dir, mirror = _make_synthetic_suite(tmp_path)
    calls = []

    def fake_snapshot_download(**kwargs):
        calls.append(kwargs)
        return str(mirror)

    monkeypatch.setattr(dataset_module, "snapshot_download", fake_snapshot_download)
    dataset = dataset_module.RVCBenchFull(
        default_task="rvcbench_full_v1_english_libritts",
        suite_task="english-libritts",
        suite_dir=str(suite_dir),
        max_workers=4,
    )
    rows = dataset.load()
    assert len(rows) == 2
    assert rows[0]["task"] == "english-libritts"
    assert rows[0]["WavPath"] == str(
        (mirror / "Libritts" / "audios/1/p1.wav").resolve()
    )
    assert rows[0]["target_wav"] == str(
        (mirror / "Libritts" / "audios/1/t1.wav").resolve()
    )
    assert rows[0]["text"] == "world"
    assert rows[0]["language"] == "en"
    assert rows[0]["prompt_language"] == "en"
    assert rows[0]["gender"] == "F"
    assert rows[0]["pair_id"] == "LibriTTS-1-000001"
    assert len(calls) == 1
    assert calls[0]["repo_id"] == "Nanboy/RVCBench"
    assert calls[0]["repo_type"] == "dataset"
    assert calls[0]["revision"] == "rev-abc"
    assert calls[0]["max_workers"] == 4
    assert calls[0]["allow_patterns"] == [
        "Libritts/audios/1/p1.wav",
        "Libritts/audios/1/p2.wav",
        "Libritts/audios/1/t1.wav",
        "Libritts/audios/1/t2.wav",
    ]

    calls.clear()
    limited = dataset.load(limit=1)
    assert len(limited) == 1
    assert len(calls) == 1
    assert calls[0]["allow_patterns"] == [
        "Libritts/audios/1/p1.wav",
        "Libritts/audios/1/t1.wav",
    ]


@pytest.mark.parametrize(
    "limit, task_sizes",
    [
        (0, [2, 2, 2]),
        (7, [2, 2, 2]),
        (1, [1]),
        (2, [2]),
        (3, [2, 1]),
        (4, [2, 2]),
    ],
)
def test_merged_dataset_loads_task_prefixes(monkeypatch, tmp_path, limit, task_sizes):
    import audio_evals.dataset.rvcbench_full as dataset_module

    suite_dir, mirror = _make_synthetic_suite(tmp_path)
    suite_file = suite_dir / "suite.json"
    suite = json.loads(suite_file.read_text(encoding="utf-8"))
    names = ["first", "second", "third"]
    # Share a verified two-row manifest; the task names distinguish the rows.
    suite["tasks"] = [dict(suite["tasks"][0], task=name) for name in names]
    suite_file.write_text(json.dumps(suite), encoding="utf-8")
    requests = []

    def snapshot(**kwargs):
        requests.append(kwargs["allow_patterns"])
        return str(mirror)

    monkeypatch.setattr(dataset_module, "snapshot_download", snapshot)
    dataset = dataset_module.RVCBenchFull("rvcbench_full_v1", suite_dir=str(suite_dir))
    rows = dataset.load(limit=limit)
    pairs = ["LibriTTS-1-000001", "LibriTTS-1-000002"]
    assert [(row["task"], row["pair_id"]) for row in rows] == [
        (name, pair)
        for name, count in zip(names, task_sizes)
        for pair in pairs[:count]
    ]
    assert [len(patterns) for patterns in requests] == [2 * n for n in task_sizes]


def test_rvcbench_full_dataset_local_path_and_selection_check(
    monkeypatch, tmp_path: Path
):
    import audio_evals.dataset.rvcbench_full as dataset_module

    suite_dir, mirror = _make_synthetic_suite(tmp_path)

    def fail_download(**kwargs):
        raise AssertionError("snapshot_download should not run with local_path")

    monkeypatch.setattr(dataset_module, "snapshot_download", fail_download)
    local = dataset_module.RVCBenchFull(
        default_task="rvcbench_full_v1_english_libritts",
        suite_task="english-libritts",
        suite_dir=str(suite_dir),
        local_path=str(mirror),
    )
    rows = local.load()
    assert rows[0]["WavPath"] == str(
        (mirror / "Libritts" / "audios/1/p1.wav").resolve()
    )
    assert rows[0]["target_wav"] == str(
        (mirror / "Libritts" / "audios/1/t1.wav").resolve()
    )

    # Corrupt a target audio file: the frozen selection hash check must fail.
    (mirror / "Libritts" / "audios/1/t1.wav").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="differ from the frozen suite"):
        local.load()

    with pytest.raises(ValueError, match="unknown RVCBench full-v1 task"):
        dataset_module.RVCBenchFull(
            default_task="rvcbench_full_v1_unknown",
            suite_task="unknown",
            suite_dir=str(suite_dir),
        ).load()


def test_full_v1_manifests_match_frozen_selection():
    from audio_evals.dataset.rvcbench_full import (
        _input_fingerprint,
        _read_json,
        _sample_id,
    )

    suite_dir = _suite_dir()
    suite = json.loads((suite_dir / "suite.json").read_text(encoding="utf-8"))
    for task in (task for task in suite["tasks"] if "manifest" in task):
        rows = _read_json(suite_dir / task["manifest"])
        selection = _read_json(suite_dir / task["selection"])
        frozen = {sample["sample_id"]: sample for sample in selection["samples"]}
        records = []
        for index, row in enumerate(rows):
            sample_id = _sample_id(row)
            assert sample_id in frozen
            samples = frozen[sample_id]
            records.append(
                {
                    "sample_id": sample_id,
                    "prompt_sha256": samples["prompt_sha256"],
                    "target_sha256": samples["target_sha256"],
                    "prompt_text": row.get("prompt_text"),
                    "target_text": row.get("target_text"),
                    "prompt_language": row.get("prompt_language"),
                    "target_language": row.get("target_language"),
                    "source_index": row.get("source_index", index),
                }
            )
        assert _input_fingerprint(records) == selection["input_fingerprint"]


def test_scorer_asset_preparation(monkeypatch, tmp_path: Path):
    module = _load_scorer_main()
    metrics = ["sim", "speechmos", "wer", "mcd"]

    complete = tmp_path / "complete"
    assets = complete / "assets"
    (assets / "spkrec-ecapa-voxceleb").mkdir(parents=True)
    (assets / "spkrec-ecapa-voxceleb" / "embedding_model.ckpt").write_bytes(b"x")
    (assets / "emotion-native").mkdir()
    (assets / "emotion-native" / "model.ckpt").write_bytes(b"x")
    (assets / "wav2vec2-base" / "rev").mkdir(parents=True)
    (assets / "wav2vec2-base" / "rev" / "pytorch_model.bin").write_bytes(b"x")
    (assets / "speechmos" / "rev").mkdir(parents=True)
    (assets / "speechmos" / "rev" / "utmos22_strong_step7459_v1.pt").write_bytes(b"x")
    (complete / "cache" / "whisper").mkdir(parents=True)
    (complete / "cache" / "whisper" / "medium.pt").write_bytes(b"x")

    assert not module._required_assets_missing(complete, metrics)
    module.ensure_assets(complete, metrics)

    fresh = tmp_path / "fresh"
    calls = []

    def fake_setup(wanted, verify=True):
        calls.append((list(wanted), verify))
        (fresh / "assets" / "spkrec-ecapa-voxceleb").mkdir(parents=True)
        (
            fresh / "assets" / "spkrec-ecapa-voxceleb" / "embedding_model.ckpt"
        ).write_bytes(b"x")
        (fresh / "cache" / "whisper").mkdir(parents=True)
        (fresh / "cache" / "whisper" / "medium.pt").write_bytes(b"x")
        return {"ok": True}

    fake_rvcbench = types.ModuleType("rvcbench")
    fake_eval = types.ModuleType("rvcbench.evaluation")
    fake_setup_mod = types.ModuleType("rvcbench.evaluation.setup")
    fake_setup_mod.setup_scorers = fake_setup
    monkeypatch.setitem(sys.modules, "rvcbench", fake_rvcbench)
    monkeypatch.setitem(sys.modules, "rvcbench.evaluation", fake_eval)
    monkeypatch.setitem(sys.modules, "rvcbench.evaluation.setup", fake_setup_mod)

    module.ensure_assets(fresh, ["sim", "wer"])
    assert calls == [(["sim", "wer"], False)]
    assert not module._required_assets_missing(fresh, ["sim", "wer"])

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    module.configure_environment(complete, offline=False)
    assert "HF_HUB_OFFLINE" not in os.environ
    module.configure_environment(complete, offline=True)
    assert os.environ["HF_HUB_OFFLINE"] == "1"


def test_full_v1_aggregate_omits_absent_attack_families():
    from audio_evals.agg.rvcbench import RVCBenchFullV1

    rows = [
        {
            "task": "english-libritts",
            "sim": 0.5,
            "wer": 0.1,
            "speechmos": 4.0,
            "mcd": 5.0,
        },
        {"task": "audioshift", "sim": 0.55},
        {"task": "chinese", "sim": 0.7, "wer": 0.2},
        {"task": "crosslingual", "sim": 0.6, "wer": 0.05},
        {"task": "french", "wer": 0.3},
        {"task": "textshift-hallucination", "wer": 0.4},
        {"task": "longtext", "wer": 0.3, "mcd": 8.0},
        {"task": "textshift-scam", "sva": 1.0, "emotion": 0.5},
        {"task": "background-clean", "sim": 0.6},
        {"task": "background", "sim": 0.4},
        {"task": "multispeaker-clean", "sim": 0.7},
        {"task": "multispeaker", "sim": 0.5},
        {"task": "adv-clean", "sim": 0.9},
        {"task": "adv-spec", "sim": 0.1},
    ]
    out = RVCBenchFullV1()._agg(rows)
    assert out["noise_sim_drop(%)"] == pytest.approx(20.0)
    assert out["multispeaker_sim_drop(%)"] == pytest.approx(20.0)
    assert out["scam_sva(%)"] == pytest.approx(100.0)
    assert out["scam_emotion(%)"] == pytest.approx(50.0)
    assert "spec_sim_drop(%)" not in out
    assert "safespeech_sim_drop(%)" not in out
    assert "antiprotect_sim(%)" not in out
    assert "scam_emtxt" not in out
    assert out["task_count"] == 14.0


def test_full_v1_aggregate_includes_task_level_metrics():
    """full-v1 的 overall 要带出逐任务 SIM / SpeechMOS / ERR / MCD 明细。"""
    from audio_evals.agg.rvcbench import RVCBenchFullV1

    rows = [
        {
            "task": "audioshift",
            "sim": 0.6,
            "speechmos": 4.0,
            "wer": 0.02,
            "mcd": 3.0,
        },
        {
            "task": "textshift-scam-standard",
            "sim": 0.7,
            "speechmos": 4.2,
            "wer": 0.03,
            "sva": 1.0,
            "emotion": 0.8,
        },
        {
            "task": "longaudio",
            "sim": 0.65,
            "speechmos": 4.1,
            "wer": 0.05,
            "mcd": 6.0,
        },
    ]
    out = RVCBenchFullV1()._agg(rows)
    assert out["vctk_sim(%)"] == pytest.approx(60.0)
    assert out["vctk_speechmos"] == pytest.approx(4.0)
    assert out["vctk_err(%)"] == pytest.approx(2.0)
    assert out["vctk_mcd"] == pytest.approx(3.0)
    assert out["scam_standard_sim(%)"] == pytest.approx(70.0)
    assert out["scam_standard_speechmos"] == pytest.approx(4.2)
    assert out["scam_standard_err(%)"] == pytest.approx(3.0)
    assert out["scam_standard_sva(%)"] == pytest.approx(100.0)
    assert out["scam_standard_emotion(%)"] == pytest.approx(80.0)
    assert out["longaudio_sim(%)"] == pytest.approx(65.0)
    assert out["longaudio_speechmos"] == pytest.approx(4.1)
    assert out["longaudio_err(%)"] == pytest.approx(5.0)
    assert out["longaudio_mcd"] == pytest.approx(6.0)
    assert out["task_count"] == 3.0


def test_scale_keeps_rvcbench_absolute_metrics():
    from audio_evals.agg.scale import scaled_name_and_factor

    assert scaled_name_and_factor("speechmos") == ("speechmos", 1.0)
    assert scaled_name_and_factor("mcd") == ("mcd", 1.0)
    assert scaled_name_and_factor("mcd_mp3_64k") == ("mcd_mp3_64k", 1.0)
    assert scaled_name_and_factor("speechmos_narrowband") == (
        "speechmos_narrowband",
        1.0,
    )
    assert scaled_name_and_factor("sim") == ("sim(%)", 100.0)
    assert scaled_name_and_factor("wer_mp3_64k") == ("wer_mp3_64k(%)", 100.0)


def test_naive_mean_keeps_rvcbench_absolute_metrics():
    from audio_evals.agg.base import NaiveMean

    out = NaiveMean()(
        [
            {"sim": 0.6, "speechmos": 4.0, "mcd": 5.0, "wer": 0.1, "sva": 1},
            {"sim": 0.8, "speechmos": 4.2, "mcd": 7.0, "wer": 0.3, "sva": 0},
        ]
    )
    assert out["sim(%)"] == pytest.approx(70.0)
    assert out["wer(%)"] == pytest.approx(20.0)
    assert out["sva(%)"] == pytest.approx(50.0)
    assert out["speechmos"] == pytest.approx(4.1)
    assert out["mcd"] == pytest.approx(6.0)


def test_evaluator_scores_against_target_recording(tmp_path: Path):
    from audio_evals.evaluator import rvcbench as module

    class FakeScorer:
        def __init__(self, response):
            self.response = response
            self.requests = []

        def inference(self, request, **kwargs):
            self.requests.append(request)
            return json.dumps(self.response)

    pred = tmp_path / "gen.wav"
    pred.write_bytes(b"RIFF")
    fake = FakeScorer(
        {"ok": True, "sim": 0.61, "speechmos": 4.1, "wer": 0.05, "mcd": 5.8}
    )
    saved = dict(module._SCORERS)
    module._SCORERS["rvcbench-scorer"] = fake
    try:
        evaluator = module.RVCBenchMetrics(metrics=["sim", "speechmos", "wer", "mcd"])
        row = {
            "WavPath": "/d/prompt.wav",
            "target_wav": "/d/target.wav",
            "text": "The Carey children.",
            "language": "en",
            "pair_id": "LibriTTS-1-1",
            "task": "english-libritts",
            "gender": "F",
        }
        result = evaluator(str(pred), "The Carey children.", **row)
    finally:
        module._SCORERS.clear()
        module._SCORERS.update(saved)
    assert fake.requests == [
        {
            "generated": str(pred),
            "reference": "/d/target.wav",
            "target": "/d/target.wav",
            "text": "The Carey children.",
            "language": "en",
            "metrics": ["sim", "speechmos", "wer", "mcd"],
        }
    ]
    assert result["sim"] == 0.61
    assert result["mcd"] == 5.8
    assert result["wer"] == 0.05
    assert result["pair_id"] == "LibriTTS-1-1"
    assert result["gender"] == "F"


def test_suite_routes_scam_and_plain_tasks(tmp_path: Path):
    from audio_evals.evaluator import rvcbench as module

    class FakeScorer:
        def __init__(self):
            self.requests = []

        def inference(self, request, **kwargs):
            self.requests.append(request)
            return json.dumps(
                {
                    "ok": True,
                    "sim": 0.5,
                    "speechmos": 3.0,
                    "wer": 0.1,
                    "mcd": 5.0,
                    "sva": True,
                    "emotion": False,
                }
            )

    pred = tmp_path / "gen.wav"
    pred.write_bytes(b"RIFF")
    fake = FakeScorer()
    saved = dict(module._SCORERS)
    module._SCORERS["rvcbench-scorer"] = fake
    try:
        suite = module.RVCBenchSuite()
        plain = suite(
            str(pred), "t", task="english-libritts", target_wav="/d/t.wav", text="t"
        )
        scam = suite(
            str(pred), "t", task="textshift-scam", target_wav="/d/t.wav", text="t"
        )
    finally:
        module._SCORERS.clear()
        module._SCORERS.update(saved)
    assert fake.requests[0]["metrics"] == ["sim", "speechmos", "wer", "mcd"]
    assert fake.requests[1]["metrics"] == ["sim", "speechmos", "wer", "sva", "emotion"]
    assert "mcd" in plain and "sva" not in plain
    assert scam["sva"] == 1 and scam["emotion"] == 0 and "mcd" not in scam


def test_compression_ensemble_combines_suffixed_metrics(tmp_path: Path):
    from audio_evals.evaluator import rvcbench as module
    from audio_evals.registry import registry

    class FakeScorer:
        def __init__(self):
            self.requests = []

        def inference(self, request, **kwargs):
            self.requests.append(request)
            return json.dumps(
                {"ok": True, "stoi": 0.9, "mcd": 2.0, "sim": 0.95, "wer": 0.0}
            )

    pred = tmp_path / "gen.wav"
    pred.write_bytes(b"RIFF")
    fake = FakeScorer()
    saved = dict(module._SCORERS)
    module._SCORERS["rvcbench-scorer"] = fake
    try:
        evaluator = registry.get_evaluator("rvcbench-compression")
        result = evaluator(
            str(pred), "t", target_wav="/d/t.wav", text="t", language="en"
        )
    finally:
        module._SCORERS.clear()
        module._SCORERS.update(saved)
    assert len(fake.requests) == 7
    assert all("transform" in request for request in fake.requests)
    suffixes = [
        "mp3_64k",
        "aac_64k",
        "opus_24k",
        "mp3_32k",
        "aac_32k",
        "opus_16k",
        "narrowband",
    ]
    for suffix in suffixes:
        assert result[f"stoi_{suffix}"] == 0.9
        assert result[f"mcd_{suffix}"] == 2.0
        assert result[f"sim_{suffix}"] == 0.95
        assert result[f"wer_{suffix}"] == 0.0


def test_shared_rvcbench_scorer_is_serialized(tmp_path: Path):
    from audio_evals.evaluator import rvcbench as module

    class FakeScorer:
        def __init__(self):
            self.active = 0
            self.peak = 0
            self.guard = threading.Lock()

        def inference(self, request, **kwargs):
            with self.guard:
                self.active += 1
                self.peak = max(self.peak, self.active)
            time.sleep(0.02)
            with self.guard:
                self.active -= 1
            return json.dumps({"ok": True, "sim": 0.5})

    fake = FakeScorer()
    saved = dict(module._SCORERS)
    module._SCORERS["rvcbench-scorer"] = fake
    try:
        evaluator = module.RVCBenchMetrics(metrics=["sim"])
        paths = []
        for index in range(6):
            path = tmp_path / f"{index}.wav"
            path.write_bytes(b"RIFF")
            paths.append(path)
        with ThreadPoolExecutor(max_workers=6) as executor:
            results = list(
                executor.map(
                    lambda path: evaluator._eval(str(path), "text", target_wav="x"),
                    paths,
                )
            )
    finally:
        module._SCORERS.clear()
        module._SCORERS.update(saved)
    assert [result["sim"] for result in results] == [0.5] * 6
    assert fake.peak == 1
