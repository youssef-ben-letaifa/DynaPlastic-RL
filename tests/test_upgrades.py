"""Unit tests for v2 upgrades: PLS disjoint CV, leave-one-mouse-out, and Prima figure helpers."""

from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.run_upgrade_phase4 import nested_disjoint_pls_predictivity, per_animal_ibl_oof_r
from src.visualization.prima_style import apply_prima_rc, draw_radar_chart


def test_nested_pls_zero_leakage_random_data() -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(240, 24))
    Y = rng.normal(size=(240, 12))
    groups = np.repeat(np.arange(12), 20)
    res = nested_disjoint_pls_predictivity(X, Y, groups=groups, n_components=4, noise_ceiling_r=1.0)
    assert abs(res["mean_r"]) < 0.25
    assert res["n_components"] == 4


def test_per_animal_lomo_random_data() -> None:
    rng = np.random.default_rng(9)
    X = rng.normal(size=(120, 16))
    Y = rng.normal(size=(120, 8))
    subjects = np.repeat([f"m{i}" for i in range(6)], 20)
    out = per_animal_ibl_oof_r(X, Y, subjects)
    assert len(out) == 6
    assert abs(float(np.mean(list(out.values())))) < 0.30


def test_prima_radar_renders_clean() -> None:
    apply_prima_rc()
    fig = plt.figure(figsize=(3, 3))
    ax = fig.add_subplot(111, projection="polar")
    draw_radar_chart(ax, ["A", "B", "C", "D"], [("M1", [0.4, 0.7, 0.5, 0.8], "#213E8A", "-")])
    plt.close(fig)
