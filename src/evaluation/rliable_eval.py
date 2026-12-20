"""RL statistical verification using rliable (Agarwal et al., NeurIPS 2021).

Computes:
  - Interquartile Mean (IQM) with 95% stratified bootstrap CIs (50,000 reps)
  - Optimality Gap with 95% stratified bootstrap CIs (50,000 reps)
  - Pairwise Probability of Improvement P(X > Y) with 95% CIs (2,000 reps)
  - Performance profiles across score thresholds tau
  - Worst-case bottom-10% regime-shift failure summary
"""

from __future__ import annotations

from typing import Any
import numpy as np


def _normalize_scores(score_dict: dict[str, np.ndarray], ref_min: float | None = None, ref_max: float | None = None) -> tuple[dict[str, np.ndarray], float, float]:
    """Min-max normalize scores across all methods to [0, 1] per task matrix [N_seeds, N_tasks]."""
    all_vals = np.concatenate([np.asarray(v, dtype=np.float64).ravel() for v in score_dict.values()])
    lo = float(np.nanmin(all_vals)) if ref_min is None else float(ref_min)
    hi = float(np.nanmax(all_vals)) if ref_max is None else float(ref_max)
    span = max(hi - lo, 1e-8)
    normed = {k: np.clip((np.asarray(v, dtype=np.float64) - lo) / span, 0.0, 1.0) for k, v in score_dict.items()}
    return normed, lo, hi


def _stratified_bootstrap_agg_ci(
    data: np.ndarray,
    reps: int,
    rng: np.random.Generator,
    alpha: float = 0.05,
    chunk_size: int = 2500,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized exact stratified bootstrap across tasks (columns), resampling seeds (rows).

    Computes [median, IQM, mean, optimality_gap(gamma=1.0)] identically to rliable.metrics
    in chunked NumPy (exact 50,000 replicates in <1s on CPU).
    """
    from rliable import metrics

    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    n_seeds, n_tasks = arr.shape
    point = np.array(
        [
            metrics.aggregate_median(arr),
            metrics.aggregate_iqm(arr),
            metrics.aggregate_mean(arr),
            metrics.aggregate_optimality_gap(arr, gamma=1.0),
        ],
        dtype=np.float64,
    )
    boot = np.empty((reps, 4), dtype=np.float64)
    n_total = n_seeds * n_tasks
    # IQM indices matching scipy.stats.trim_mean(..., 0.25) on flattened sorted array
    trim_k = int(np.floor(0.25 * n_total))
    col_idx = np.arange(n_tasks)[None, None, :]

    pos = 0
    while pos < reps:
        b = min(chunk_size, reps - pos)
        idx = rng.integers(0, n_seeds, size=(b, n_seeds, n_tasks))
        samples = arr[idx, col_idx]  # [b, n_seeds, n_tasks]
        flat = samples.reshape(b, n_total)
        flat_sorted = np.sort(flat, axis=1)
        boot[pos : pos + b, 0] = np.median(flat_sorted, axis=1)
        boot[pos : pos + b, 1] = np.mean(flat_sorted[:, trim_k : n_total - trim_k], axis=1)
        boot[pos : pos + b, 2] = np.mean(flat, axis=1)
        boot[pos : pos + b, 3] = np.mean(np.maximum(1.0 - flat, 0.0), axis=1)
        pos += b

    lo = np.percentile(boot, 100.0 * (alpha / 2.0), axis=0)
    hi = np.percentile(boot, 100.0 * (1.0 - alpha / 2.0), axis=0)
    return point, np.vstack([lo, hi])


def _stratified_bootstrap_prof_ci(
    data: np.ndarray,
    tau_arr: np.ndarray,
    reps: int,
    rng: np.random.Generator,
    alpha: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized stratified bootstrap CIs for performance profiles."""
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    n_seeds, n_tasks = arr.shape
    point = np.array([float(np.mean(arr >= t)) for t in tau_arr], dtype=np.float64)
    idx = rng.integers(0, n_seeds, size=(reps, n_seeds, n_tasks))
    flat = arr[idx, np.arange(n_tasks)[None, None, :]].reshape(reps, n_seeds * n_tasks)
    boot = np.column_stack([np.mean(flat >= t, axis=1) for t in tau_arr])
    lo = np.percentile(boot, 100.0 * (alpha / 2.0), axis=0)
    hi = np.percentile(boot, 100.0 * (1.0 - alpha / 2.0), axis=0)
    return point, np.vstack([lo, hi])


def _stratified_poi_ci(
    x: np.ndarray,
    y: np.ndarray,
    poi_fn: Any,
    reps: int,
    rng: np.random.Generator,
    alpha: float = 0.05,
) -> tuple[float, list[float]]:
    """Vectorized stratified bootstrap CI for pairwise Probability of Improvement P(X > Y)."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    n_seeds, n_tasks = xa.shape
    point = float(poi_fn(xa, ya))
    col = np.arange(n_tasks)[None, None, :]
    ix = rng.integers(0, n_seeds, size=(reps, n_seeds, n_tasks))
    iy = rng.integers(0, n_seeds, size=(reps, n_seeds, n_tasks))
    xs = xa[ix, col]  # [reps, n_seeds, n_tasks]
    ys = ya[iy, col]
    # Exact Mann-Whitney U per task averaged across tasks
    diff = xs[:, :, None, :] - ys[:, None, :, :]  # [reps, n_s, n_s, n_t]
    wins = (diff > 0.0).astype(np.float64) + 0.5 * (diff == 0.0).astype(np.float64)
    boot = wins.mean(axis=(1, 2, 3))
    return point, [float(np.percentile(boot, 100.0 * (alpha / 2.0))), float(np.percentile(boot, 100.0 * (1.0 - alpha / 2.0)))]


def run_rliable_evaluation(
    score_dict_raw: dict[str, np.ndarray],
    bootstrap_reps: int = 50000,
    poi_reps: int = 2000,
    reference_algo: str = "dynaplastic_full",
    tau_grid: np.ndarray | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full rliable stratified bootstrap suite on {algo: array[num_seeds, num_tasks]}."""
    from rliable import metrics

    normed, lo, hi = _normalize_scores(score_dict_raw)
    rng = np.random.default_rng(seed)

    summary_by_algo: dict[str, dict[str, Any]] = {}
    for algo in score_dict_raw:
        raw_arr = np.asarray(score_dict_raw[algo], dtype=np.float64)
        p, c = _stratified_bootstrap_agg_ci(normed[algo], reps=int(bootstrap_reps), rng=rng)
        q10 = float(np.nanpercentile(raw_arr, 10))
        worst_mask = raw_arr <= q10
        worst_mean = float(np.nanmean(raw_arr[worst_mask])) if np.any(worst_mask) else q10
        summary_by_algo[algo] = {
            "n_seeds": int(raw_arr.shape[0]),
            "n_tasks": int(raw_arr.shape[1]) if raw_arr.ndim > 1 else 1,
            "raw_mean": float(np.nanmean(raw_arr)),
            "raw_std": float(np.nanstd(raw_arr)),
            "raw_bottom_10pct_threshold": q10,
            "raw_bottom_10pct_mean": worst_mean,
            "median": float(p[0]),
            "median_ci": [float(c[0, 0]), float(c[1, 0])],
            "iqm": float(p[1]),
            "iqm_ci": [float(c[0, 1]), float(c[1, 1])],
            "mean": float(p[2]),
            "mean_ci": [float(c[0, 2]), float(c[1, 2])],
            "optimality_gap": float(p[3]),
            "optimality_gap_ci": [float(c[0, 3]), float(c[1, 3])],
        }

    # Pairwise Probability of Improvement: P(reference_algo > other)
    poi_results: dict[str, dict[str, Any]] = {}
    if reference_algo in normed:
        for other in normed:
            if other == reference_algo:
                continue
            k = f"{reference_algo}_vs_{other}"
            val, ci = _stratified_poi_ci(
                normed[reference_algo],
                normed[other],
                metrics.probability_of_improvement,
                reps=int(poi_reps),
                rng=rng,
            )
            poi_results[k] = {
                "probability_of_improvement": val,
                "ci_95": ci,
                "significant_gt_half": bool(ci[0] > 0.5),
                "significant_lt_half": bool(ci[1] < 0.5),
            }

    # Performance profiles across score thresholds tau in [0, 1] with stratified bootstrap CIs
    if tau_grid is None:
        tau_grid = np.linspace(0.0, 1.0, 21)
    tau_arr = np.asarray(tau_grid, dtype=np.float64)
    profile_algos: dict[str, dict[str, list[float]]] = {}
    for algo in normed:
        p_pt, p_ci = _stratified_bootstrap_prof_ci(normed[algo], tau_arr, reps=2000, rng=rng)
        profile_algos[algo] = {
            "fraction": [float(v) for v in p_pt],
            "ci_low": [float(v) for v in p_ci[0]],
            "ci_high": [float(v) for v in p_ci[1]],
        }
    profile_out = {"tau_grid": [float(x) for x in tau_arr], "algos": profile_algos}

    return {
        "normalization": {"min": lo, "max": hi},
        "bootstrap_reps": int(bootstrap_reps),
        "poi_reps": int(poi_reps),
        "reference_algo": reference_algo,
        "summary_by_algo": summary_by_algo,
        "probability_of_improvement": poi_results,
        "performance_profiles": profile_out,
    }


def compute_recovery_half_life(
    episode_returns: np.ndarray,
    regime_ids: np.ndarray,
    target_fraction: float = 0.90,
) -> list[dict[str, Any]]:
    """Compute episodes required after each regime shift to recover >=90% of pre-shift mean."""
    ep_r = np.asarray(episode_returns, dtype=np.float64)
    reg = np.asarray(regime_ids, dtype=np.int64)
    events: list[dict[str, Any]] = []
    shift_indices = np.where(reg[1:] != reg[:-1])[0] + 1
    for i, s_idx in enumerate(shift_indices):
        pre_start = shift_indices[i - 1] if i > 0 else 0
        post_end = shift_indices[i + 1] if i + 1 < len(shift_indices) else len(ep_r)
        pre_slice = ep_r[max(pre_start, s_idx - 15) : s_idx]
        post_slice = ep_r[s_idx:post_end]
        if pre_slice.size == 0 or post_slice.size == 0:
            continue
        pre_mean = float(np.mean(pre_slice))
        # Handle negative returns (e.g., Reacher-v5) cleanly via shift baseline
        post_init = float(post_slice[0])
        threshold = post_init + target_fraction * max(0.0, pre_mean - post_init)
        if pre_mean <= post_init:
            # No drop occurred at shift => instant recovery
            rec_ep = 0
            recovered = True
        else:
            # 3-episode moving average for robustness
            if post_slice.size >= 3:
                smooth = np.convolve(post_slice, np.ones(3) / 3.0, mode="valid")
            else:
                smooth = post_slice
            hits = np.where(smooth >= threshold)[0]
            if hits.size > 0:
                rec_ep = int(hits[0])
                recovered = True
            else:
                rec_ep = int(post_slice.size)
                recovered = False
        events.append(
            {
                "shift_episode": int(s_idx),
                "from_regime": int(reg[s_idx - 1]),
                "to_regime": int(reg[s_idx]),
                "pre_mean": pre_mean,
                "post_init": post_init,
                "post_final_mean": float(np.mean(post_slice[-min(10, post_slice.size) :])),
                "recovery_episodes_90pct": rec_ep,
                "recovered": recovered,
            }
        )
    return events
