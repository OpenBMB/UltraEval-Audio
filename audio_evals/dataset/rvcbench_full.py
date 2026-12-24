"""RVCBench full-v1 dataset aligned with the official ``rvcbench`` suite loader.

The official ``rvcbench`` package ships the full-v1 protocol under
``rvcbench/suites/full_v1`` (``suite.json``, ``*.metadata.json.gz`` and
``*.selection.json.gz``). This loader reads those package files directly: it uses
an already-installed ``rvcbench`` package, an existing ``envs/rvcbench``, or
``suite_dir``; when none is present it downloads the lightweight wheel
(``pip download --no-deps rvcbench==2.2.1``) and extracts ``suites/full_v1`` into
``init_model/rvcbench/suites/full_v1``.

- ``suite.json`` defines the task list and pins ``hf_dataset_id`` / ``hf_revision``;
- ``*.metadata.json.gz`` lists each task's pairs and prompt/target audio files;
- audio is fetched from HuggingFace Hub with ``snapshot_download(allow_patterns=...)``
  (or read from a local dataset mirror via ``local_path``);
- ``*.selection.json.gz`` freezes the official subset and per-file sha256 hashes,
  which are verified before evaluation (matching
  ``rvcbench.benchmark.submission._task_samples``).
"""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from huggingface_hub import snapshot_download
from huggingface_hub.errors import HfHubHTTPError

from audio_evals.constants import DEFAULT_MODEL_PATH
from audio_evals.dataset.dataset import Dataset as BaseDataset

logger = logging.getLogger(__name__)

MANIFEST_FIELDS = (
    "dataset_name",
    "pair_id",
    "speaker_id",
    "prompt_text",
    "prompt_language",
    "target_text",
    "target_language",
    "prompt_file_name",
    "target_file_name",
)
SKIP_FIELDS = (
    "split",
    "manifest_variant",
    "source_manifest",
    "source_row",
)
_FINGERPRINT_FIELDS = (
    "sample_id",
    "prompt_sha256",
    "target_sha256",
    "prompt_text",
    "target_text",
    "prompt_language",
    "target_language",
    "source_index",
)
RVCBENCH_VERSION = "2.2.1"
_RATE_LIMITED = (
    "The Hugging Face Hub is rate-limiting the download. Log in with `hf auth login` "
    "(or set HF_TOKEN) and rerun; files already downloaded are reused. For a large "
    "suite, download the dataset once and pass it with `local_path`."
)


def _download_rvcbench_suites() -> Optional[Path]:
    """Fetch the lightweight ``rvcbench`` wheel and extract only its suite manifests."""
    target = Path(DEFAULT_MODEL_PATH) / "rvcbench" / "suites" / "full_v1"
    if (target / "suite.json").is_file():
        return target

    logger.info(
        "RVCBench full-v1 suite manifests missing; downloading rvcbench==%s (no deps)",
        RVCBENCH_VERSION,
    )
    with tempfile.TemporaryDirectory(prefix="rvcbench-wheel-") as tmp:
        tmp_path = Path(tmp)
        cmd = [
            sys.executable,
            "-m",
            "pip",
            "download",
            "--no-deps",
            "--dest",
            str(tmp_path),
            "--retries",
            "0",
            "--timeout",
            "30",
            f"rvcbench=={RVCBENCH_VERSION}",
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
        except Exception as exc:
            logger.warning("pip download rvcbench failed: %s", exc)
            return None

        wheels = list(tmp_path.glob("rvcbench-*.whl"))
        if not wheels:
            logger.warning("pip download did not produce a rvcbench wheel")
            return None

        prefix = "rvcbench/suites/full_v1/"
        with zipfile.ZipFile(wheels[0]) as archive:
            target.mkdir(parents=True, exist_ok=True)
            for member in archive.infolist():
                if not member.filename.startswith(prefix) or member.is_dir():
                    continue
                rel = Path(member.filename[len(prefix) :])
                if rel.is_absolute() or ".." in rel.parts:
                    continue
                destination = target / rel
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, destination.open("wb") as output:
                    shutil.copyfileobj(source, output)

    if (target / "suite.json").is_file():
        return target
    return None


def find_suite_dir(suite_dir: Optional[str] = None) -> Path:
    """Locate ``rvcbench/suites/full_v1`` from a package, env, or auto-download."""
    if suite_dir:
        path = Path(suite_dir).expanduser()
        if not (path / "suite.json").is_file():
            raise FileNotFoundError(f"RVCBench suite.json not found under {path}")
        return path

    candidates = []
    env_dir = os.environ.get("RVCBENCH_SUITE_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir).expanduser())

    spec = importlib.util.find_spec("rvcbench")
    if spec and spec.origin:
        candidates.append(Path(spec.origin).resolve().parent / "suites" / "full_v1")

    candidates.append(Path(DEFAULT_MODEL_PATH) / "rvcbench" / "suites" / "full_v1")

    roots = [Path.cwd(), Path(__file__).resolve().parents[2]]
    seen = set()
    for root in roots:
        if root in seen:
            continue
        seen.add(root)
        candidates.extend(
            sorted(
                (root / "envs" / "rvcbench" / "lib").glob(
                    "python*/site-packages/rvcbench/suites/full_v1"
                )
            )
        )

    for candidate in candidates:
        if (candidate / "suite.json").is_file():
            return candidate

    downloaded = _download_rvcbench_suites()
    if downloaded is not None:
        return downloaded

    raise FileNotFoundError(
        "RVCBench full-v1 suite manifests not found. Install the official package "
        "in the main environment (`pip install --no-deps rvcbench==2.2.1`), or pass "
        "`suite_dir` / set `RVCBENCH_SUITE_DIR`."
    )


def load_suite(suite_dir: Optional[str] = None) -> dict:
    path = find_suite_dir(suite_dir)
    return json.loads((path / "suite.json").read_text(encoding="utf-8"))


def _read_json(path: Path):
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sample_id(record: dict) -> str:
    """Match ``rvcbench.benchmark.artifacts.sample_id`` for manifest rows."""
    identity = {
        key: str(record.get(key) or "") for key in ("dataset_name", "split", "pair_id")
    }
    identity["speaker_id"] = str(record.get("speaker_id"))
    if record.get("manifest_variant"):
        identity["manifest_variant"] = str(record["manifest_variant"])
    if not identity["pair_id"]:
        identity.update(
            prompt=str(
                record.get("prompt_file_name")
                or Path(str(record.get("prompt_file_name") or "")).name
            ),
            target=str(
                record.get("target_file_name")
                or Path(str(record.get("target_file_name") or "")).name
            ),
            prompt_text=record.get("prompt_text"),
            target_text=record.get("target_text"),
        )
    return _digest(identity)


def _input_fingerprint(records: List[dict]) -> str:
    return _digest(
        [{key: record[key] for key in _FINGERPRINT_FIELDS} for record in records]
    )


class RVCBenchFull(BaseDataset):
    """Load RVCBench full-v1 rows with official suite manifests and HF audio files."""

    def __init__(
        self,
        default_task: str,
        ref_col: str = "text",
        name: str = "Nanboy/RVCBench",
        suite_task: str = "all",
        revision: Optional[str] = None,
        suite_dir: Optional[str] = None,
        max_workers: int = 4,
        local_path: str = "",
        col_aliases: Optional[Dict[str, str]] = None,
    ):
        super().__init__(default_task, ref_col, col_aliases)
        self.name = name
        self.suite_task = suite_task
        self.suite_dir = find_suite_dir(suite_dir)
        self.max_workers = max(1, int(max_workers))
        self.local_path = local_path
        self._suite = load_suite(str(self.suite_dir))
        self.revision = revision or self._suite.get("hf_revision")

    def _selected_tasks(self) -> List[dict]:
        tasks = [task for task in self._suite["tasks"] if "manifest" in task]
        if self.suite_task and self.suite_task != "all":
            matches = [task for task in tasks if task["task"] == self.suite_task]
            if not matches:
                available = ", ".join(task["task"] for task in tasks)
                raise ValueError(
                    f"unknown RVCBench full-v1 task {self.suite_task!r}; "
                    f"available: {available}"
                )
            return matches
        return tasks

    @staticmethod
    def _task_prefix(task: dict) -> str:
        return "" if task.get("paths") == "repo" else task["hf_config_name"]

    def _task_root(self, task: dict, rows: List[dict]) -> Path:
        prefix = self._task_prefix(task)
        if self.local_path:
            base = Path(self.local_path).expanduser().resolve()
            return base / prefix if prefix else base

        names = sorted(
            {
                row[key]
                for row in rows
                for key in ("prompt_file_name", "target_file_name")
                if row.get(key)
            }
        )
        patterns = [f"{prefix}/{name}" if prefix else name for name in names]
        for attempt in range(1, 7):
            try:
                local = Path(
                    snapshot_download(
                        repo_id=self.name,
                        repo_type="dataset",
                        revision=self.revision,
                        max_workers=self.max_workers,
                        allow_patterns=patterns,
                    )
                )
                if all((local / prefix / name).is_file() for name in names):
                    return local / prefix if prefix else local
            except HfHubHTTPError as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status != 429:
                    raise
                if attempt == 6:
                    raise RuntimeError(_RATE_LIMITED) from exc
            if attempt == 6:
                raise RuntimeError(_RATE_LIMITED)
            time.sleep(min(300, 60 * attempt))
        raise RuntimeError(_RATE_LIMITED)

    def _verify_selection(
        self,
        task: dict,
        root: Path,
        records: List[dict],
        *,
        full_task: bool,
    ) -> None:
        selection_name = task.get("selection")
        if not selection_name:
            return
        selection_path = self.suite_dir / selection_name
        if not selection_path.is_file():
            logger.warning("RVCBench selection file missing: %s", selection_path)
            return
        selection = _read_json(selection_path)
        frozen = {sample["sample_id"]: sample for sample in selection["samples"]}
        mismatched = [
            record["pair_id"]
            for record in records
            if record["sample_id"] not in frozen
            or record["prompt_sha256"] != frozen[record["sample_id"]]["prompt_sha256"]
            or record["target_sha256"] != frozen[record["sample_id"]]["target_sha256"]
        ]
        if mismatched:
            raise ValueError(
                f"Task {task['task']}: inputs under {root} differ from the frozen suite "
                f"(mismatched pairs: {', '.join(mismatched[:10])})"
            )
        if full_task:
            expected = selection.get("input_fingerprint")
            actual = _input_fingerprint(records)
            if expected and actual != expected:
                raise ValueError(
                    f"Task {task['task']}: inputs under {root} differ from the frozen suite "
                    "(transcripts or metadata)"
                )
        else:
            # Partial loads (--limit) cannot compute the full-task fingerprint; the
            # per-sample prompt/target hashes above still verify every loaded row.
            logger.debug(
                "Skipped full-task input_fingerprint check for partial load of %s",
                task["task"],
            )

    def _load_task(
        self, task: dict, limit: int, hash_cache: Dict[str, str]
    ) -> List[Dict[str, Any]]:
        manifest_rows = _read_json(self.suite_dir / task["manifest"])
        rows = manifest_rows[:limit] if limit and limit > 0 else manifest_rows
        full_task = len(rows) == len(manifest_rows)
        root = self._task_root(task, rows)

        def file_hash(path: Path) -> str:
            key = str(path)
            if key not in hash_cache:
                hash_cache[key] = _file_hash(path)
            return hash_cache[key]

        records = []
        built_rows = []
        for index, record in enumerate(rows):
            prompt_rel = record.get("prompt_file_name")
            target_rel = record.get("target_file_name")
            prompt_path = (root / prompt_rel).resolve() if prompt_rel else Path("")
            target_path = (root / target_rel).resolve() if target_rel else prompt_path
            sample_id = _sample_id(record)
            prompt_sha = file_hash(prompt_path) if prompt_rel else None
            target_sha = file_hash(target_path) if target_rel else prompt_sha
            records.append(
                {
                    "sample_id": sample_id,
                    "pair_id": str(record.get("pair_id") or ""),
                    "speaker_id": str(record.get("speaker_id")),
                    "target_text": record.get("target_text"),
                    "prompt_text": record.get("prompt_text"),
                    "language": record.get("target_language"),
                    "prompt_language": record.get("prompt_language"),
                    "target_language": record.get("target_language"),
                    "source_index": record.get("source_index", index),
                    "manifest_variant": record.get("manifest_variant", "default"),
                    "prompt_sha256": prompt_sha,
                    "target_sha256": target_sha,
                }
            )

            row = {
                "task": task["task"],
                "dataset_name": record.get("dataset_name"),
                "pair_id": record["pair_id"],
                "speaker_id": str(record.get("speaker_id")),
                "WavPath": str(prompt_path) if prompt_rel else "",
                "prompt_text": record.get("prompt_text") or "",
                "prompt_language": str(record.get("prompt_language") or "").lower(),
                "text": record["target_text"],
                "language": str(record.get("target_language") or "").lower(),
                "target_wav": (
                    str(target_path)
                    if target_rel
                    else (str(prompt_path) if prompt_rel else "")
                ),
                "source_index": record.get("source_index", index),
            }
            group_columns = task.get("group_by") or []
            if isinstance(group_columns, str):
                group_columns = [group_columns]
            for column in group_columns:
                row[column] = record.get(column)
            for key, value in record.items():
                if (
                    key not in row
                    and key not in MANIFEST_FIELDS
                    and key not in SKIP_FIELDS
                ):
                    row[key] = value
            built_rows.append(row)

        self._verify_selection(task, root, records, full_task=full_task)
        logger.info(
            "Loaded RVCBench full-v1 task %s: %d rows from %s",
            task["task"],
            len(built_rows),
            root,
        )
        return built_rows

    def load(self, limit: int = 0) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        remaining = int(limit) if limit and limit > 0 else 0
        hash_cache: Dict[str, str] = {}
        for task in self._selected_tasks():
            if remaining and remaining <= 0:
                break
            loaded = self._load_task(task, remaining, hash_cache)
            rows.extend(loaded)
            if remaining:
                remaining -= len(loaded)
        return rows
