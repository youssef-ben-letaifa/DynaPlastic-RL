"""Phase 0 environment snapshot and CPU threading benchmark.

Writes a JSON artifact with OS, CPU, RAM, disk, Python, installed package versions,
and measured throughput across PyTorch thread settings and BLAS worker limits.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "results" / "environment_snapshot.json"

PACKAGES_TO_CHECK = [
    "torch",
    "numpy",
    "scipy",
    "pandas",
    "scikit-learn",
    "statsmodels",
    "pyyaml",
    "pytest",
    "matplotlib",
    "seaborn",
    "gymnasium",
    "neurogym",
    "stable-baselines3",
    "sb3-contrib",
    "rliable",
    "mujoco",
    "myosuite",
    "ONE-api",
    "ibllib",
    "dandi",
    "pynwb",
    "h5py",
    "remfile",
]


def _get_memory_gb() -> dict[str, float | None]:
    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_OperatingSystem | Select-Object TotalVisibleMemorySize,FreePhysicalMemory | ConvertTo-Json",
            ],
            text=True,
            timeout=10,
        )
        data = json.loads(out)
        total_gb = float(data["TotalVisibleMemorySize"]) / (1024.0 * 1024.0)
        free_gb = float(data["FreePhysicalMemory"]) / (1024.0 * 1024.0)
        return {"total_gib": round(total_gb, 3), "free_gib": round(free_gb, 3)}
    except Exception:
        return {"total_gib": None, "free_gib": None}


def _get_cpu_info() -> dict[str, object]:
    info: dict[str, object] = {
        "processor": platform.processor(),
        "logical_cores": os.cpu_count(),
        "physical_cores": None,
        "name": None,
        "max_clock_mhz": None,
    }
    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed | ConvertTo-Json",
            ],
            text=True,
            timeout=10,
        )
        data = json.loads(out)
        if isinstance(data, list):
            data = data[0]
        info["name"] = data.get("Name")
        info["physical_cores"] = data.get("NumberOfCores")
        info["logical_cores"] = data.get("NumberOfLogicalProcessors")
        info["max_clock_mhz"] = data.get("MaxClockSpeed")
    except Exception:
        pass
    return info


def _get_package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for pkg in PACKAGES_TO_CHECK:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def _get_cuda_packages() -> list[str]:
    bad: list[str] = []
    for dist in metadata.distributions():
        name = (dist.metadata.get("Name") or "").lower()
        if any(tok in name for tok in ("nvidia-", "cuda", "cudnn", "cublas", "nccl")):
            bad.append(name)
    return sorted(set(bad))


def _check_latex_tools() -> dict[str, str | None]:
    tools = ["pdflatex", "xelatex", "lualatex", "bibtex", "latexmk", "tectonic"]
    return {t: shutil.which(t) for t in tools}


def _benchmark_torch_threads() -> list[dict[str, object]]:
    import torch

    rows: list[dict[str, object]] = []
    # Representative compact RNN workload (batch=32, seq=100, input=16, hidden=96)
    batch, seq_len, inp, hid = 32, 100, 16, 96
    for n_threads in (1, 2, 4, 8, 16):
        torch.set_num_threads(n_threads)
        torch.manual_seed(0)
        gru = torch.nn.GRU(inp, hid, batch_first=True)
        head = torch.nn.Linear(hid, 4)
        x = torch.randn(batch, seq_len, inp)

        # Warmup
        for _ in range(3):
            y, _ = gru(x)
            loss = head(y).pow(2).mean()
            loss.backward()
            gru.zero_grad(set_to_none=True)
            head.zero_grad(set_to_none=True)

        iters = 30
        t0 = time.perf_counter()
        for _ in range(iters):
            y, _ = gru(x)
            loss = head(y).pow(2).mean()
            loss.backward()
            gru.zero_grad(set_to_none=True)
            head.zero_grad(set_to_none=True)
        dt = time.perf_counter() - t0
        rows.append(
            {
                "num_threads": n_threads,
                "workload": "GRU(16->96) fwd+bwd batch=32 seq=100",
                "iterations": iters,
                "total_sec": round(dt, 4),
                "ms_per_iter": round(1000.0 * dt / iters, 3),
                "iters_per_sec": round(iters / dt, 2),
            }
        )
    return rows


def _benchmark_mujoco_cpu() -> dict[str, object]:
    out: dict[str, object] = {"mujoco_ok": False, "reacher_ok": False, "halfcheetah_ok": False}
    try:
        import gymnasium as gym
        import mujoco

        out["mujoco_version"] = mujoco.__version__
        out["mujoco_ok"] = True

        for env_id, key in (("Reacher-v4", "reacher"), ("HalfCheetah-v4", "halfcheetah")):
            try:
                env = gym.make(env_id)
                obs, _ = env.reset(seed=0)
                t0 = time.perf_counter()
                steps = 2000
                for _ in range(steps):
                    action = env.action_space.sample()
                    obs, r, term, trunc, info = env.step(action)
                    if term or trunc:
                        obs, _ = env.reset()
                dt = time.perf_counter() - t0
                env.close()
                out[f"{key}_ok"] = True
                out[f"{key}_steps_per_sec"] = round(steps / dt, 1)
                out[f"{key}_obs_shape"] = list(obs.shape)
            except Exception as exc:
                out[f"{key}_error"] = repr(exc)
    except Exception as exc:
        out["error"] = repr(exc)
    return out


def _benchmark_neurogym_cpu() -> dict[str, object]:
    out: dict[str, object] = {"neurogym_ok": False}
    try:
        import neurogym as ngym

        env = ngym.make("PerceptualDecisionMaking-v0")
        obs, info = env.reset(seed=0)
        t0 = time.perf_counter()
        steps = 2000
        for _ in range(steps):
            obs, r, term, trunc, info = env.step(env.action_space.sample())
            if term or trunc:
                obs, info = env.reset()
        dt = time.perf_counter() - t0
        env.close()
        out["neurogym_ok"] = True
        out["pdm_steps_per_sec"] = round(steps / dt, 1)
        out["pdm_obs_shape"] = list(obs.shape)
    except Exception as exc:
        out["error"] = repr(exc)
    return out


def _get_torch_info() -> dict[str, object]:
    import torch

    return {
        "version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "mkldnn_available": torch.backends.mkldnn.is_available(),
        "openmp_available": torch.backends.openmp.is_available(),
        "default_num_threads": torch.get_num_threads(),
        "num_interop_threads": torch.get_num_interop_threads(),
    }


def _get_disk_info() -> dict[str, float]:
    usage = shutil.disk_usage(ROOT)
    return {
        "total_gib": round(usage.total / (1024.0**3), 2),
        "used_gib": round(usage.used / (1024.0**3), 2),
        "free_gib": round(usage.free / (1024.0**3), 2),
    }


def main() -> None:
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    snapshot = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "workspace_root": str(ROOT),
        "os": {
            "platform": platform.platform(),
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
        },
        "cpu": _get_cpu_info(),
        "memory": _get_memory_gb(),
        "disk": _get_disk_info(),
        "python": {
            "version": sys.version,
            "executable": sys.executable,
        },
        "torch": _get_torch_info(),
        "cuda_packages_installed": _get_cuda_packages(),
        "packages": _get_package_versions(),
        "latex_tools": _check_latex_tools(),
        "benchmarks": {
            "torch_gru_threads": _benchmark_torch_threads(),
            "mujoco_cpu": _benchmark_mujoco_cpu(),
            "neurogym_cpu": _benchmark_neurogym_cpu(),
        },
    }
    RESULTS_PATH.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    print(f"Wrote {RESULTS_PATH}")
    print(json.dumps(snapshot["benchmarks"], indent=2))


if __name__ == "__main__":
    main()
