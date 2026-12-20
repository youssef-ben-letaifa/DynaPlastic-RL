# Phase 1 Gate Report — Zero-Leakage Data & Environment Pipeline

## Loaded Real Neural Datasets
- **ibl_brainwide_subset**: `12` subjects, `12` sessions, `32` neurons, `1440` valid samples (`0` NaN margin samples), disk=`1431.3 MB`, strategy=`animal_disjoint_60_20_20`, SHA-256=`630f9cc9c2e6129a...`
- **mcmaze_000128**: `1` subjects, `1` sessions, `182` neurons, `5000` valid samples (`398` NaN margin samples), disk=`686.79 MB`, strategy=`condition_disjoint_60_20_20_with_nan_margins`, SHA-256=`a35e4c5f3b8e7880...`
- **mcmaze_000140**: `1` subjects, `1` sessions, `142` neurons, `1875` valid samples (`148` NaN margin samples), disk=`686.79 MB`, strategy=`condition_disjoint_60_20_20_with_nan_margins`, SHA-256=`f453a39fc799b70d...`

**Gate 1 Status:** Artifact logged in `results/split_manifests.json`; see `pytest tests/test_leakage_and_splits.py` output.
