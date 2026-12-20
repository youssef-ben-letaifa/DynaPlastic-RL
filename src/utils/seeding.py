"""Deterministic seeding, SHA-256 provenance hashing, and JSONL experiment logging."""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np


def configure_worker_threads(num_threads: int = 1) -> None:
    """Pin BLAS/OpenMP thread pools to prevent thrashing inside CPU subprocess workers."""
    val = str(int(num_threads))
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = val


def set_global_seed(seed: int, deterministic_torch: bool = True) -> dict[str, int]:
    """Seed Python, NumPy, and PyTorch (when installed) deterministically."""
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    result = {"python": seed, "numpy": seed}
    try:
        import torch

        torch.manual_seed(seed)
        if deterministic_torch:
            torch.use_deterministic_algorithms(True, warn_only=True)
        result["torch"] = seed
    except ImportError:
        pass
    return result


def seed_gym_env(env: Any, seed: int) -> Any:
    """Seed Gymnasium environment action/observation spaces and reset with seed."""
    seed = int(seed)
    if hasattr(env, "action_space") and env.action_space is not None:
        env.action_space.seed(seed)
    if hasattr(env, "observation_space") and env.observation_space is not None:
        env.observation_space.seed(seed)
    return env.reset(seed=seed)


def _canonicalize(obj: Any) -> Any:
    if is_dataclass(obj):
        return asdict(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, Mapping):
        return {str(k): _canonicalize(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_canonicalize(v) for v in obj]
    return obj


def compute_config_hash(config: Mapping[str, Any]) -> str:
    """Compute a stable SHA-256 hex digest of a configuration mapping."""
    payload = json.dumps(_canonicalize(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_file_sha256(path: str | Path) -> str:
    """Compute the SHA-256 hex digest of a file on disk."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_code_provenance(repo_root: str | Path | None = None, fallback_file: str | Path | None = None) -> dict[str, str]:
    """Return git commit hash (if in a git repo) or fallback file SHA-256."""
    cwd = Path(repo_root) if repo_root else Path.cwd()
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        commit = proc.stdout.strip()
        if commit:
            return {"git_commit": commit}
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        pass

    if fallback_file is not None and Path(fallback_file).is_file():
        return {"git_commit": "nogit", "file_sha256": compute_file_sha256(fallback_file)}
    return {"git_commit": "nogit"}


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


class JSONLExperimentLogger:
    """Append-only JSONL logger stamping every record with provenance metadata."""

    def __init__(
        self,
        log_path: str | Path,
        config: Mapping[str, Any],
        seed: int,
        run_id: str | None = None,
        repo_root: str | Path | None = None,
        source_file: str | Path | None = None,
    ) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.seed = int(seed)
        self.config_hash = compute_config_hash(config)
        self.run_id = run_id or f"seed{self.seed}_{self.config_hash[:8]}"
        self.provenance = get_code_provenance(repo_root=repo_root, fallback_file=source_file)

        self.log_event(
            {
                "event": "run_header",
                "config": _canonicalize(config),
            }
        )

    def log_event(self, payload: Mapping[str, Any]) -> None:
        record = {
            "timestamp": utc_now_iso(),
            "run_id": self.run_id,
            "seed": self.seed,
            "config_hash": self.config_hash,
            **self.provenance,
            **_canonicalize(payload),
        }
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")
            fh.flush()
