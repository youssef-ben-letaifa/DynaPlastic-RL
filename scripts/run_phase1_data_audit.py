"""Phase 1 data download, integrity verification, and split manifest generator."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.neuro_alignment.data_loaders import (
    CACHE_DIR,
    MANIFEST_PATH,
    load_ibl_brainwide_subset,
    load_mcmaze_dandi_subset,
    save_split_manifests,
)


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024.0 * 1024.0), 2)


def main() -> None:
    report: dict[str, object] = {"datasets": {}, "errors": {}}
    datasets = []

    print("=== Downloading/Loading IBL Brain-wide Map subset (10-12 mice, animal-disjoint) ===")
    try:
        ibl_ds = load_ibl_brainwide_subset(target_mice=12, max_neurons_per_session=32, seed=0)
        datasets.append(ibl_ds)
        s = ibl_ds.summary()
        s["cache_size_mb"] = _dir_size_mb(CACHE_DIR / "ibl")
        report["datasets"]["ibl_brainwide_subset"] = s
        print(f"IBL OK: subjects={s['n_subjects']}, sessions={s['n_sessions']}, trials={s['n_samples_valid']}, neurons={s['n_neurons']}, disk={s['cache_size_mb']} MB")
    except Exception as exc:
        report["errors"]["ibl_brainwide_subset"] = repr(exc)
        print(f"IBL ERROR: {exc}")

    print("=== Downloading/Loading MC_Maze (DANDI:000128 / NLB mirrors, condition-disjoint) ===")
    mc_loaded = False
    for dandi_id in ("000128", "000140", "000139"):
        try:
            mc_ds = load_mcmaze_dandi_subset(dandiset_id=dandi_id, bin_ms=20, max_trials=200, seed=0)
            datasets.append(mc_ds)
            s = mc_ds.summary()
            s["cache_size_mb"] = _dir_size_mb(CACHE_DIR / "mcmaze")
            report["datasets"][mc_ds.name] = s
            print(f"MC_Maze ({dandi_id}) OK: subjects={s['n_subjects']}, neurons={s['n_neurons']}, valid_bins={s['n_samples_valid']}, nan_margins={s['n_nan_margin_samples']}, disk={s['cache_size_mb']} MB")
            mc_loaded = True
            # Load MC_Maze-M & MC_Maze-S if available, up to 2 datasets
            if len([d for d in datasets if d.name.startswith("mcmaze")]) >= 2:
                break
        except Exception as exc:
            report["errors"][f"mcmaze_{dandi_id}"] = repr(exc)
            print(f"MC_Maze ({dandi_id}) WARNING: {exc}")

    if datasets:
        save_split_manifests(datasets, MANIFEST_PATH)
        print(f"Saved split manifests to {MANIFEST_PATH}")

    out_path = ROOT / "results" / "metrics" / "phase1_data_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved Phase 1 data audit to {out_path}")


if __name__ == "__main__":
    main()
