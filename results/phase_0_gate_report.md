# Phase 0 Gate Report — Environment Audit & Scaffold

**Workspace Root:** `<REPO_ROOT>` (self-contained repository root)
**Timestamp (UTC):** `2026-12-19T22:22:16.458997+00:00`

## Hardware Snapshot
- **OS:** Windows-10-10.0.26300-SP0
- **CPU:** AMD Ryzen 9 270 w/ Radeon 780M Graphics (8 physical / 16 logical cores, 4001 MHz)
- **RAM:** 31.263 GiB total (16.085 GiB free at snapshot)
- **Disk Free:** 633.3 GiB / 952.71 GiB

## Python, PyTorch & CUDA Audit
- **Python:** `3.11.9 (tags/v3.11.9:de54cf5, Apr  2 2024, 10:12:12) [MSC v.1938 64 bit (AMD64)]` (`<REPO_ROOT>\.venv\Scripts\python.exe`)
- **PyTorch:** `2.16.0+cpu` (CUDA available: `False`, CUDA build: `None`)
- **CUDA/NVIDIA packages installed:** `[]` (clean CPU-only install verified)
- **MKL-DNN / OpenMP:** `True` / `True`

## Key Installed Package Versions
- `numpy`: 2.4.6, `scipy`: 1.17.1, `pandas`: 3.1.2, `scikit-learn`: 1.9.1, `statsmodels`: 0.15.0
- `gymnasium`: 0.29.1 (pinned by `neurogym` 1.0.8), `mujoco`: 4.2.0, `rliable`: 1.2.0, `stable-baselines3`: 2.9.2, `sb3-contrib`: 2.9.2
- `ONE-api`: 3.6.2, `ibllib`: 4.2.0, `dandi`: 0.86.0, `pynwb`: 4.2.0, `h5py`: 3.16.0, `remfile`: 0.1.17

## MyoSuite vs. MuJoCo CPU Decision
- `uv pip install --dry-run myosuite` showed `myosuite==3.1.0` requires downgrading `mujoco` (`4.2.0` → `3.17.0`), downgrading `websockets` (`17.4` → `16.1.1`), and installing 34 extra dependencies (`onnxruntime`, `viser`, `huggingface-hub`, `trimesh`, etc.).
- **Selected Suite B backend:** Clean **Gymnasium MuJoCo CPU** (`Reacher-v4` & `HalfCheetah-v4`, since `gymnasium==0.29.1` exposes `v4` rather than `v5`) wrapped with explicit 3CC-r progressive fatigue, Harris-Wolpert motor noise, and sequential mass/friction shifts (`0.5× → 1.0× → 1.5× → 2.0×`).

## CPU Thread Benchmark (`GRU(16→96)` fwd+bwd, batch=32, seq=100)
| Threads | Total (s) | ms/iter | iters/s |
|---:|---:|---:|---:|
| 1 | 0.7631 | 25.438 | 39.31 |
| 2 | 0.7391 | 24.638 | 40.59 |
| 4 | 0.7422 | 24.739 | 40.42 |
| 8 | 0.7563 | 25.210 | 39.67 |
| 16 | 0.8751 | 29.169 | 34.28 |

## Environment Simulation Throughput (CPU)
- **NeuroGym `PerceptualDecisionMaking-v0`:** `178506.1 steps/sec` (obs shape `[3]`)
- **MuJoCo `Reacher-v4`:** `14769.8 steps/sec` (obs shape `[11]`)
- **MuJoCo `HalfCheetah-v4`:** `12929.5 steps/sec` (obs shape `[17]`)

## LaTeX Toolchain Status
- Local LaTeX engine available: `False` ({'pdflatex': None, 'xelatex': None, 'lualatex': None, 'bibtex': None, 'latexmk': None, 'tectonic': None}). Phase 6 manuscript will be written and audited programmatically via `scripts/audit_manuscript_numbers.py`; PDF compilation requires installing MiKTeX / TeX Live / `tectonic` if desired locally.

**Gate 0 Status:** PASS (Proceeding through full autonomous pipeline per explicit user instruction.)
