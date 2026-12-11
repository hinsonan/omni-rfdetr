"""Multi-dataset download plans, persistent job-state ledgers and detached execution."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

from omni.core.storage import atomic_json, safe_path, utc_now
from omni.data import sources
from omni.data.subset import FetchJob, selection_tag


@dataclass(frozen=True)
class DownloadPlan:
    """Validated multi-dataset download plan loaded from YAML or JSON."""

    name: str
    root: Path | None
    jobs: tuple[FetchJob, ...]
    max_transfer_gb: float | None = None
    max_storage_gb: float | None = None
    reserve_gb: float | None = None
    dataset_workers: int | None = None
    max_host_connections: int | None = None


def load_plan(
    path: Path,
    *,
    default_seed: int = 42,
    default_workers: int = 8,
    default_checkpoint: int = 500,
    excluded: frozenset[str] = frozenset(),
) -> DownloadPlan:
    """Load and validate a YAML or JSON multi-dataset download plan.

    Args:
        path: Path to the plan file (``.yaml``, ``.yml`` or ``.json``).
        default_seed: Fallback seed when a job omits ``seed``.
        default_workers: Fallback ``download_workers`` when plan/job omit it.
        default_checkpoint: Fallback ``checkpoint_every`` when plan/job omit it.
        excluded: Image keys excluded from every job in the plan.

    Returns:
        A validated ``DownloadPlan``.

    Raises:
        ValueError: If the file is missing, malformed, names an unknown dataset,
            uses an invalid split/role, or contains duplicate selection targets.
    """
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"Download plan not found: {resolved}")
    raw_text = resolved.read_text(encoding="utf-8")
    doc = json.loads(raw_text) if resolved.suffix.lower() == ".json" else yaml.safe_load(raw_text)
    if not isinstance(doc, dict):
        raise ValueError(f"Download plan must be a mapping: {resolved}")
    if doc.get("schema", 1) != 1:
        raise ValueError(f"Unsupported download plan schema: {doc.get('schema')!r}")
    name = str(doc.get("name") or resolved.stem).strip()
    if not name:
        raise ValueError("Download plan name must be non-empty.")
    defaults = doc.get("defaults") or {}
    budget = doc.get("budget") or {}
    raw_jobs = doc.get("jobs")
    if not isinstance(raw_jobs, list) or not raw_jobs:
        raise ValueError("Download plan must define a non-empty 'jobs' list.")
    plan_workers = int(defaults.get("download_workers", default_workers))
    plan_checkpoint = int(defaults.get("checkpoint_every", default_checkpoint))
    plan_seed = int(defaults.get("seed", default_seed))
    jobs = tuple(
        _parse_job(entry, plan_seed, plan_workers, plan_checkpoint, excluded) for entry in raw_jobs
    )
    _validate_unique_targets(jobs)
    root_value = doc.get("root")
    return DownloadPlan(
        name=name,
        root=Path(str(root_value)).expanduser().resolve() if root_value else None,
        jobs=jobs,
        max_transfer_gb=_optional_float(budget.get("max_transfer_gb")),
        max_storage_gb=_optional_float(budget.get("max_storage_gb")),
        reserve_gb=_optional_float(budget.get("reserve_gb")),
        dataset_workers=_optional_int(defaults.get("dataset_workers")),
        max_host_connections=_optional_int(defaults.get("max_host_connections")),
    )


def plan_state_dir(root: Path, plan_name: str) -> Path:
    """Return the directory holding ``state.json`` and ``run.log`` for one plan."""
    return safe_path(root, f"raw/.omni-downloads/{plan_name}")


def read_plan_status(root: Path, plan_name: str) -> dict[str, Any]:
    """Read the persisted state ledger for ``plan_name`` under ``root``.

    Args:
        root: Data root holding ``raw/.omni-downloads/``.
        plan_name: Plan identifier.

    Returns:
        The parsed state document.

    Raises:
        ValueError: If no state file exists for ``plan_name``.
    """
    path = plan_state_dir(root, plan_name) / "state.json"
    if not path.is_file():
        raise ValueError(f"No download plan state found at {path}")
    result: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return result


def format_plan_status(state: dict[str, Any]) -> str:
    """Render a compact multi-line status table from a plan state document."""
    lines = [
        f"Plan: {state.get('plan')}  status={state.get('status')}  "
        f"pid={state.get('pid')}  updated={state.get('updated_utc')}",
    ]
    jobs: dict[str, dict[str, Any]] = state.get("jobs") or {}
    for key in sorted(jobs):
        job = jobs[key]
        downloaded = int(job.get("downloaded", 0))
        selected = int(job.get("selected", 0))
        progress = f"{downloaded}/{selected}" if selected else str(downloaded)
        err = f"  error={job['error']}" if job.get("error") else ""
        lines.append(f"  {key:<36} {str(job.get('status', 'pending')):<10} {progress}{err}")
    return "\n".join(lines)


class PlanState:
    """Thread-safe persistent job ledger written atomically as datasets progress."""

    def __init__(self, root: Path, plan_name: str, jobs: tuple[FetchJob, ...]) -> None:
        self.root = root
        self.plan_name = plan_name
        self.directory = plan_state_dir(root, plan_name)
        self.path = self.directory / "state.json"
        self._lock = threading.Lock()
        self.data: dict[str, Any] = {
            "schema": 1,
            "plan": plan_name,
            "pid": os.getpid(),
            "status": "running",
            "started_utc": utc_now(),
            "updated_utc": utc_now(),
            "jobs": {
                _job_key(job): {
                    "dataset": job.dataset,
                    "tag": selection_tag(job),
                    "split": job.split,
                    "requested": job.count,
                    "status": "pending",
                    "selected": 0,
                    "downloaded": 0,
                    "error": None,
                }
                for job in jobs
            },
        }
        self._flush()

    def mark_running(self, job: FetchJob) -> None:
        """Record that a dataset job has started."""
        with self._lock:
            entry = self.data["jobs"][_job_key(job)]
            entry["status"] = "running"
            entry["started_utc"] = utc_now()
            entry["error"] = None
            self._flush()

    def mark_progress(self, job: FetchJob, downloaded: int, selected: int) -> None:
        """Record per-job checkpoint counts."""
        with self._lock:
            entry = self.data["jobs"][_job_key(job)]
            entry["downloaded"] = downloaded
            entry["selected"] = selected
            self._flush()

    def mark_complete(self, job: FetchJob, selected: int) -> None:
        """Record that a dataset job finished cleanly."""
        with self._lock:
            entry = self.data["jobs"][_job_key(job)]
            entry["status"] = "complete"
            entry["selected"] = selected
            entry["downloaded"] = selected
            entry["finished_utc"] = utc_now()
            self._flush()

    def mark_failed(self, job: FetchJob, error: BaseException) -> None:
        """Record a dataset job failure without aborting the ledger."""
        with self._lock:
            entry = self.data["jobs"][_job_key(job)]
            entry["status"] = "failed"
            entry["error"] = str(error)
            entry["finished_utc"] = utc_now()
            self._flush()

    def finish(self, *, failed: int) -> None:
        """Record final plan status after all scheduled jobs settle."""
        with self._lock:
            self.data["status"] = "completed_with_failures" if failed else "complete"
            self.data["finished_utc"] = utc_now()
            self._flush()

    def _flush(self) -> None:
        """Write ``state.json`` atomically while holding ``self._lock``."""
        self.data["updated_utc"] = utc_now()
        atomic_json(self.path, self.data)


def detach_fetch(argv: list[str], root: Path, plan_name: str) -> int:
    """Spawn a detached background ``python -m omni`` process for a fetch command.

    Args:
        argv: Original CLI arguments (``--detach`` is stripped in the child).
        root: Data root where the background log is written.
        plan_name: Plan identifier used to name the state/log directory.

    Returns:
        PID of the detached child process.
    """
    state_dir = plan_state_dir(root, plan_name)
    state_dir.mkdir(parents=True, exist_ok=True)
    log_path = state_dir / "run.log"
    child_args = [arg for arg in argv if arg != "--detach"]
    with log_path.open("ab") as log_handle:
        process = subprocess.Popen(
            [sys.executable, "-m", "omni", *child_args],
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    print(f"Detached fetch pid={process.pid} log={log_path}")
    return process.pid


def _parse_job(
    entry: Any,
    default_seed: int,
    default_workers: int,
    default_checkpoint: int,
    excluded: frozenset[str],
) -> FetchJob:
    """Validate and construct one ``FetchJob`` from a plan entry.

    Args:
        entry: Mapping describing one dataset job.
        default_seed: Default seed when omitted.
        default_workers: Default per-dataset download workers.
        default_checkpoint: Default checkpoint interval.
        excluded: Image keys excluded globally.

    Returns:
        A validated ``FetchJob``.

    Raises:
        ValueError: If the entry is invalid or names an unsupported dataset/split.
    """
    if not isinstance(entry, dict):
        raise ValueError("Each job in a download plan must be a mapping.")
    dataset = str(entry.get("dataset") or "").strip()
    if dataset not in sources.DATASETS:
        raise ValueError(f"Unknown dataset in plan: {dataset!r}")
    spec = sources.DATASETS[dataset]
    split = str(entry.get("split") or next(iter(spec.sources)))
    if split not in spec.sources:
        raise ValueError(f"{dataset} supports only splits {tuple(spec.sources)}, got {split!r}.")
    role = str(entry.get("role") or "train")
    if role not in {"smoke", "train", "dev", "eval"}:
        raise ValueError(f"Invalid role in plan: {role!r}")
    if role in {"train", "dev"} and split != "train":
        raise ValueError(f"{dataset}/{split}: role {role!r} requires a train split.")
    full = bool(entry.get("full", False))
    count = None if full else _optional_int(entry.get("max_images"))
    if count is not None and count <= 0:
        raise ValueError(f"{dataset}: max_images must be positive.")
    workers = int(entry.get("download_workers", default_workers))
    checkpoint = int(entry.get("checkpoint_every", default_checkpoint))
    if workers <= 0 or checkpoint <= 0:
        raise ValueError(f"{dataset}: download_workers and checkpoint_every must be positive.")
    max_per_group = _optional_int(entry.get("max_per_group"))
    if max_per_group is not None and max_per_group <= 0:
        raise ValueError(f"{dataset}: max_per_group must be positive.")
    raw_options = entry.get("options") or {}
    if not isinstance(raw_options, dict):
        raise ValueError(f"{dataset}: options must be a mapping.")
    options = tuple(sorted((str(k), str(v)) for k, v in raw_options.items()))
    req = frozenset(str(c) for c in (entry.get("required_classes") or ()))
    return FetchJob(
        dataset=dataset,
        split=split,
        count=count,
        seed=int(entry.get("seed", default_seed)),
        role=role,
        excluded=excluded,
        download_workers=workers,
        checkpoint_every=checkpoint,
        name=str(entry["name"]) if entry.get("name") else None,
        required_classes=req,
        max_per_group=max_per_group,
        options=options,
    )


def _validate_unique_targets(jobs: tuple[FetchJob, ...]) -> None:
    """Reject plans where two jobs would write to the same selection directory.

    Args:
        jobs: Parsed plan jobs.

    Raises:
        ValueError: If two jobs share ``(dataset, selection_tag)``.
    """
    seen: set[str] = set()
    for job in jobs:
        key = _job_key(job)
        if key in seen:
            raise ValueError(f"Duplicate selection target in download plan: {key}")
        seen.add(key)


def _job_key(job: FetchJob) -> str:
    """Return the unique ``dataset/tag`` identifier for one job.

    Args:
        job: Fetch job.

    Returns:
        Stable ``dataset/tag`` key.
    """
    return f"{job.dataset}/{selection_tag(job)}"


def _optional_int(value: Any) -> int | None:
    """Convert a non-null config value to ``int``."""
    return None if value is None else int(value)


def _optional_float(value: Any) -> float | None:
    """Convert a non-null config value to ``float``."""
    return None if value is None else float(value)
