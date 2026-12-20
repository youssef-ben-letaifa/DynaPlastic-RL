# Contributing to DynaPlastic-RL

Thank you for your interest in contributing! This repository follows strict scientific reproducibility and zero-leakage evaluation standards.

## Guidelines

1. **Zero Data Leakage:** All train/validation/test splits must remain strictly animal-disjoint (IBL) or condition-disjoint (`MC_Maze`). Fit scalers and inner CV hyperparameter selection strictly on training folds.
2. **Parameter Parity:** Any new recurrent baseline or ablation must be parameter-matched to the reference budget via `compute_matched_hidden_size()` in `src/algorithms/dynaplastic_rl.py`.
3. **Provenance Stamping:** Experiment logs must record UTC timestamp, random seed, configuration SHA-256 hash, and code provenance. Never commit fabricated, rounded, or manually edited metrics.
4. **Dual Null Controls:** New brain-alignment metrics must be evaluated against both `untrained_random_rnn` and IAAFT phase-shuffled surrogates.
5. **Do Not Commit Heavy/Private Files:** Keep `data_cache/`, `Report/`, `manuscript/`, and `.venv/` out of pull requests. Only commit updated `results/checkpoints/*.pt` when intentionally publishing verified model releases.

## Running Checks Locally

```bash
pytest tests -v
python scripts/verify_reproducibility.py
```

When adding a new algorithm component or metric, include deterministic unit tests under `tests/`.
