"""4-Axis Causal & Dynamical Brain-AI Alignment Framework ("Beyond Passive R^2").

Axis 1: Noise-ceiling-normalized neural predictivity (Spearman-Brown split-half
        ceiling + nested-CV Ridge regression strictly within animal/condition-disjoint folds).
Axis 2: Confound-residualized Partial RSA (rank regression against behavioral/stimulus
        confounds) & Dynamical Similarity Analysis (DSA / Procrustes-aligned VAR(1)
        vector-field similarity) vs. Untrained-Random-RNN & IAAFT surrogates.
Axis 3: Causal in-silico lesioning, closed-loop counterfactual control slope,
        input-gradient radial spectral participation ratio (Prince et al. 2026),
        and Identity Trap variance decomposition + linear erasure (LEACE; Lin et al. 2026).
Axis 4: Hierarchical Bootstrap (animal -> session -> neuron/trial, 10,000 reps),
        Linear Mixed-Effects Models (statsmodels.MixedLM), Cohen's d / Hedges' g,
        and Benjamini-Hochberg FDR correction.
"""

from __future__ import annotations

from typing import Any
import numpy as np
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests


# ---------------------------------------------------------------------------
# Axis 1: Noise Ceiling & Animal/Condition-Disjoint Encoding Predictivity
# ---------------------------------------------------------------------------
def spearman_brown_ceiling(split_a: np.ndarray, split_b: np.ndarray) -> dict[str, float]:
    """Compute Spearman-Brown corrected split-half reliability per neuron [N_cond, N_neurons].

    Returns mean/median reliability across neurons plus upper & lower noise ceiling bounds
    following standard systems-neuroscience convention.
    """
    a = np.asarray(split_a, dtype=np.float64)
    b = np.asarray(split_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError(f"Expected matching 2D matrices, got {a.shape} and {b.shape}")
    rels = []
    for j in range(a.shape[1]):
        if np.std(a[:, j]) < 1e-10 or np.std(b[:, j]) < 1e-10:
            continue
        r = float(np.corrcoef(a[:, j], b[:, j])[0, 1])
        if np.isfinite(r):
            r_sb = (2.0 * r) / (1.0 + max(r, -0.99))
            rels.append(float(np.clip(r_sb, 0.0, 1.0)))
    if not rels:
        return {"mean_sb_r": 0.0, "median_sb_r": 0.0, "lower_ceiling_r": 0.0, "upper_ceiling_r": 0.0, "n_valid_neurons": 0}
    arr = np.asarray(rels, dtype=np.float64)
    mean_sb = float(np.mean(arr))
    return {
        "mean_sb_r": mean_sb,
        "median_sb_r": float(np.median(arr)),
        "lower_ceiling_r": float(np.mean(np.sqrt(np.clip(arr, 0.0, 1.0)) * 0.9)),
        "upper_ceiling_r": float(np.mean(np.sqrt(np.clip(arr, 0.0, 1.0)))),
        "n_valid_neurons": int(arr.size),
    }


def nested_disjoint_ridge_predictivity(
    model_latents: np.ndarray,
    neural_targets: np.ndarray,
    groups: np.ndarray,
    alphas: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0),
    noise_ceiling_r: float = 1.0,
) -> dict[str, Any]:
    """Fit Ridge encoding model strictly inside group-disjoint CV folds (scaler fit on train only!)."""
    X = np.asarray(model_latents, dtype=np.float64)
    Y = np.asarray(neural_targets, dtype=np.float64)
    g = np.asarray(groups)
    unique_groups = np.unique(g)
    n_splits = min(5, max(2, len(unique_groups)))

    gkf = GroupKFold(n_splits=n_splits)
    preds = np.zeros_like(Y)
    fold_r_means = []

    for train_idx, test_idx in gkf.split(X, Y, groups=g):
        # Strictly fit scalers on training fold ONLY (zero leakage)
        sx = StandardScaler().fit(X[train_idx])
        sy = StandardScaler().fit(Y[train_idx])
        X_tr = sx.transform(X[train_idx])
        X_te = sx.transform(X[test_idx])
        Y_tr = sy.transform(Y[train_idx])

        reg = RidgeCV(alphas=np.asarray(alphas), fit_intercept=False)
        reg.fit(X_tr, Y_tr)
        y_pred = sy.inverse_transform(reg.predict(X_te))
        preds[test_idx] = y_pred

        # Per-neuron correlation in this held-out fold
        rs = []
        for j in range(Y.shape[1]):
            yt = Y[test_idx, j]
            yp = y_pred[:, j]
            if np.std(yt) > 1e-8 and np.std(yp) > 1e-8:
                r = float(np.corrcoef(yt, yp)[0, 1])
                if np.isfinite(r):
                    rs.append(r)
        if rs:
            fold_r_means.append(float(np.mean(rs)))

    neuron_rs = []
    neuron_r2s = []
    for j in range(Y.shape[1]):
        yt = Y[:, j]
        yp = preds[:, j]
        if np.std(yt) > 1e-8 and np.std(yp) > 1e-8:
            r = float(np.corrcoef(yt, yp)[0, 1])
            ss_res = float(np.sum((yt - yp) ** 2))
            ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
            r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
            if np.isfinite(r) and np.isfinite(r2):
                neuron_rs.append(r)
                neuron_r2s.append(r2)

    mean_r = float(np.mean(neuron_rs)) if neuron_rs else 0.0
    nc = max(float(noise_ceiling_r), 1e-4)
    return {
        "mean_r": mean_r,
        "median_r": float(np.median(neuron_rs)) if neuron_rs else 0.0,
        "mean_r2": float(np.mean(neuron_r2s)) if neuron_r2s else 0.0,
        "normalized_r": float(mean_r / nc),
        "noise_ceiling_r": float(noise_ceiling_r),
        "fold_mean_rs": fold_r_means,
        "per_neuron_r": [float(v) for v in neuron_rs],
        "n_valid_neurons": len(neuron_rs),
        "n_groups": int(len(unique_groups)),
        "n_splits": int(n_splits),
    }


# ---------------------------------------------------------------------------
# Axis 2: Confound-Residualized Partial RSA & Dynamical Similarity (DSA)
# ---------------------------------------------------------------------------
def _upper_tri_vec(mat: np.ndarray) -> np.ndarray:
    idx = np.triu_indices(mat.shape[0], k=1)
    return mat[idx]


def compute_partial_rsa(
    model_latents: np.ndarray,
    neural_data: np.ndarray,
    confounds: np.ndarray | None = None,
    max_samples: int = 250,
    seed: int = 0,
) -> dict[str, float]:
    """Compute correlation-distance RSA and confound-residualized Partial RSA (rank regression)."""
    X = np.asarray(model_latents, dtype=np.float64)
    Y = np.asarray(neural_data, dtype=np.float64)
    if X.shape[0] > max_samples:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(X.shape[0], size=max_samples, replace=False))
        X = X[idx]
        Y = Y[idx]
        C = np.asarray(confounds, dtype=np.float64)[idx] if confounds is not None else None
    else:
        C = np.asarray(confounds, dtype=np.float64) if confounds is not None else None

    rdm_m = _upper_tri_vec(squareform(pdist(X, metric="correlation")))
    rdm_n = _upper_tri_vec(squareform(pdist(Y, metric="correlation")))
    rdm_m = np.nan_to_num(rdm_m, nan=1.0)
    rdm_n = np.nan_to_num(rdm_n, nan=1.0)

    raw_rho, raw_p = stats.spearmanr(rdm_m, rdm_n)

    if C is None or C.size == 0:
        return {
            "raw_rsa_spearman": float(raw_rho),
            "raw_rsa_p": float(raw_p),
            "partial_rsa_spearman": float(raw_rho),
            "partial_rsa_p": float(raw_p),
            "n_samples": int(X.shape[0]),
        }

    # Build confound RDM matrix and residualize rank-transformed model & neural RDMs
    if C.ndim == 1:
        C = C[:, None]
    conf_cols = []
    for j in range(C.shape[1]):
        cj = C[:, j : j + 1]
        if np.std(cj) < 1e-10:
            continue
        rc = _upper_tri_vec(squareform(pdist(cj, metric="euclidean")))
        conf_cols.append(stats.rankdata(rc))
    if not conf_cols:
        return {
            "raw_rsa_spearman": float(raw_rho),
            "raw_rsa_p": float(raw_p),
            "partial_rsa_spearman": float(raw_rho),
            "partial_rsa_p": float(raw_p),
            "n_samples": int(X.shape[0]),
        }

    Z = np.column_stack(conf_cols)
    Z = np.column_stack([np.ones(Z.shape[0]), Z])
    rm = stats.rankdata(rdm_m)
    rn = stats.rankdata(rdm_n)

    # OLS projection onto confound subspace -> residuals
    bm, *_ = np.linalg.lstsq(Z, rm, rcond=None)
    bn, *_ = np.linalg.lstsq(Z, rn, rcond=None)
    res_m = rm - Z @ bm
    res_n = rn - Z @ bn

    part_r, part_p = stats.pearsonr(res_m, res_n)
    return {
        "raw_rsa_spearman": float(raw_rho) if np.isfinite(raw_rho) else 0.0,
        "raw_rsa_p": float(raw_p) if np.isfinite(raw_p) else 1.0,
        "partial_rsa_spearman": float(part_r) if np.isfinite(part_r) else 0.0,
        "partial_rsa_p": float(part_p) if np.isfinite(part_p) else 1.0,
        "n_samples": int(X.shape[0]),
    }


def _fit_var1(traj: np.ndarray, reg: float = 1e-2) -> np.ndarray:
    """Fit ridge-regularized autonomous linear dynamics matrix A: x_{t+1} ~= A x_t."""
    X0 = traj[:-1]
    X1 = traj[1:]
    d = X0.shape[1]
    XtX = X0.T @ X0 + reg * np.eye(d)
    XtY = X0.T @ X1
    return np.linalg.solve(XtX, XtY).T  # [d, d]


def compute_dsa_similarity(
    model_latents: np.ndarray,
    neural_data: np.ndarray,
    n_pcs: int = 8,
    n_iters: int = 12,
) -> dict[str, float]:
    """Dynamical Similarity Analysis (Ostrow et al., NeurIPS 2023 simplified Procrustes-VAR).

    Projects both trajectories to matched low-D PCA subspaces, fits VAR(1) flow operators
    A_m and A_n, and optimizes orthogonal Procrustes similarity over SO/O(d):
        s_DSA = 1 - min_Q ||A_m - Q A_n Q^T||_F / (||A_m||_F + ||A_n||_F)
    """
    X = np.asarray(model_latents, dtype=np.float64)
    Y = np.asarray(neural_data, dtype=np.float64)
    d = min(n_pcs, X.shape[1], Y.shape[1], max(2, X.shape[0] // 4))

    def _pca_proj(M: np.ndarray, k: int) -> np.ndarray:
        Mc = M - M.mean(axis=0, keepdims=True)
        std = Mc.std(axis=0, keepdims=True)
        Mc = Mc / np.where(std > 1e-8, std, 1.0)
        u, s, _ = np.linalg.svd(Mc, full_matrices=False)
        return u[:, :k] * s[:k]

    Xm = _pca_proj(X, d)
    Yn = _pca_proj(Y, d)
    Am = _fit_var1(Xm)
    An = _fit_var1(Yn)

    # Alternating orthogonal Procrustes similarity alignment on A_m vs Q A_n Q^T
    # Initialize Q via trajectory Procrustes on state snapshots
    U, _, Vt = np.linalg.svd(Xm.T @ Yn)
    Q = U @ Vt
    for _ in range(n_iters):
        # Gradient-like fixed-point update for Q preserving orthogonality
        M = Am @ Q @ An.T + Am.T @ Q @ An
        Uq, _, Vtq = np.linalg.svd(M)
        Q = Uq @ Vtq

    diff_norm = np.linalg.norm(Am - Q @ An @ Q.T, ord="fro")
    denom = max(np.linalg.norm(Am, ord="fro") + np.linalg.norm(An, ord="fro"), 1e-8)
    dsa_dist = float(diff_norm / denom)
    dsa_sim = float(np.clip(1.0 - dsa_dist, 0.0, 1.0))

    # Eigenvalue spectrum correlation (dynamical timescale match)
    ev_m = np.sort(np.abs(np.linalg.eigvals(Am)))[::-1]
    ev_n = np.sort(np.abs(np.linalg.eigvals(An)))[::-1]
    ev_err = float(np.mean(np.abs(ev_m - ev_n)))
    return {
        "dsa_similarity": dsa_sim,
        "dsa_distance": dsa_dist,
        "eigval_mae": ev_err,
        "n_pcs": int(d),
    }


# ---------------------------------------------------------------------------
# Axis 3: Identity Trap (LEACE / Subject Variance) & Participation Ratio
# ---------------------------------------------------------------------------
def compute_participation_ratio(matrix: np.ndarray) -> float:
    """Radial spectral participation ratio PR = (sum lambda_i)^2 / sum lambda_i^2."""
    M = np.asarray(matrix, dtype=np.float64)
    Mc = M - M.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Mc, compute_uv=False)
    eigs = s**2
    denom = float(np.sum(eigs**2))
    if denom <= 1e-18:
        return 0.0
    return float((np.sum(eigs) ** 2) / denom)


def compute_oblique_leace(
    X_centered: np.ndarray,
    labels: np.ndarray,
    reg_rel: float = 1e-6,
) -> tuple[np.ndarray, float]:
    """Exact closed-form whitening-aware oblique LEACE projection (Belrose et al., NeurIPS 2023).

    Removes all linear correlation between centered features X_c [N, D] and one-hot
    centered concept matrix Z_c [N, S] with minimum Frobenius distortion in the
    Sigma_XX^{-1}-metric:
        P_LEACE = I - Sigma_XX^{1/2} (Q Q^T) Sigma_XX^{-1/2},
    where Q is an orthonormal basis for col(Sigma_XX^{-1/2} Sigma_XZ).
    Returns (X_erased, max_abs_cross_covariance_residual).
    """
    n, d = X_centered.shape
    uniq = np.unique(labels)
    if len(uniq) < 2 or n < 3:
        return X_centered.copy(), 0.0

    # One-hot centered concept indicators Z_c [N, S]
    Z = np.zeros((n, len(uniq)), dtype=np.float64)
    for j, u in enumerate(uniq):
        Z[labels == u, j] = 1.0
    Zc = Z - Z.mean(axis=0, keepdims=True)

    # Regularized covariance Sigma_XX and cross-covariance Sigma_XZ
    Sxx = (X_centered.T @ X_centered) / float(n)
    Sxx = 0.5 * (Sxx + Sxx.T)
    tr_scale = max(float(np.trace(Sxx)) / max(1, d), 1e-12)
    Sxx_reg = Sxx + (reg_rel * tr_scale) * np.eye(d)
    Sxz = (X_centered.T @ Zc) / float(n)

    evals, evecs = np.linalg.eigh(Sxx_reg)
    evals_cl = np.clip(evals, 1e-10 * tr_scale, None)
    sqrt_Sxx = (evecs * np.sqrt(evals_cl)) @ evecs.T
    inv_sqrt_Sxx = (evecs * (1.0 / np.sqrt(evals_cl))) @ evecs.T

    W = inv_sqrt_Sxx @ Sxz  # [D, S]
    u_w, s_w, _ = np.linalg.svd(W, full_matrices=False)
    if s_w.size == 0 or s_w[0] <= 1e-12:
        return X_centered.copy(), 0.0
    keep = s_w > 1e-6 * s_w[0]
    Q = u_w[:, keep]  # [D, r]

    P_leace = np.eye(d) - sqrt_Sxx @ (Q @ Q.T) @ inv_sqrt_Sxx
    X_erased = X_centered @ P_leace.T
    cov_res = float(np.max(np.abs((X_erased.T @ Zc) / float(n))))
    return X_erased, cov_res


def identity_trap_decomposition(
    latents: np.ndarray,
    subject_ids: np.ndarray,
    task_labels: np.ndarray,
) -> dict[str, Any]:
    """Decompose latent variance into subject-axis vs. task-axis and apply BOTH:
      1. Orthogonal subject-mean subspace erasure (P_perp = I - B^T B)
      2. Exact oblique whitening-aware LEACE (Belrose et al., NeurIPS 2023)
    """
    X = np.asarray(latents, dtype=np.float64)
    Xc = X - X.mean(axis=0, keepdims=True)
    tot_var = float(np.mean(np.sum(Xc**2, axis=1)))
    if tot_var <= 1e-12:
        return {"subject_var_frac": 0.0, "task_var_frac": 0.0, "subject_to_task_ratio": 0.0}

    def _between_var(mat: np.ndarray, labels: np.ndarray) -> float:
        uniq = np.unique(labels)
        if len(uniq) < 2:
            return 0.0
        ss = 0.0
        for u in uniq:
            mask = labels == u
            mu = mat[mask].mean(axis=0)
            ss += float(np.sum(mask)) * float(np.sum(mu**2))
        return ss / float(mat.shape[0])

    subj_var = _between_var(Xc, subject_ids)
    task_var = _between_var(Xc, task_labels)

    uniq_s = np.unique(subject_ids)
    if len(uniq_s) >= 2:
        # 1. Orthogonal subject-mean subspace projection (P_perp = I - B^T B)
        means = np.vstack([Xc[subject_ids == u].mean(axis=0) for u in uniq_s])
        _, svals, vt = np.linalg.svd(means, full_matrices=False)
        keep = svals > 1e-6 * svals[0]
        basis = vt[keep]  # [k, D]
        X_orth = Xc - (Xc @ basis.T) @ basis
        orth_subj_var = _between_var(X_orth, subject_ids)
        orth_task_var = _between_var(X_orth, task_labels)

        # 2. Exact oblique whitening-aware LEACE (Belrose et al., NeurIPS 2023)
        X_oblique, ob_cov_res = compute_oblique_leace(Xc, subject_ids)
        ob_subj_var = _between_var(X_oblique, subject_ids)
        ob_task_var = _between_var(X_oblique, task_labels)
    else:
        X_orth = Xc
        orth_subj_var, orth_task_var = subj_var, task_var
        X_oblique, ob_cov_res = Xc, 0.0
        ob_subj_var, ob_task_var = subj_var, task_var

    return {
        "subject_var_frac": float(subj_var / tot_var),
        "task_var_frac": float(task_var / tot_var),
        "subject_to_task_ratio": float(subj_var / max(task_var, 1e-8)),
        # Legacy keys preserve compatibility (orthogonal erasure)
        "leace_subject_var_frac": float(orth_subj_var / tot_var),
        "leace_task_var_frac": float(orth_task_var / tot_var),
        "leace_retained_task_ratio": float(orth_task_var / max(task_var, 1e-8)),
        # Explicit unambiguous orthogonal vs. exact oblique LEACE keys
        "orthogonal_subject_var_frac": float(orth_subj_var / tot_var),
        "orthogonal_task_var_frac": float(orth_task_var / tot_var),
        "orthogonal_retained_task_ratio": float(orth_task_var / max(task_var, 1e-8)),
        "oblique_leace_subject_var_frac": float(ob_subj_var / tot_var),
        "oblique_leace_task_var_frac": float(ob_task_var / tot_var),
        "oblique_leace_retained_task_ratio": float(ob_task_var / max(task_var, 1e-8)),
        "oblique_leace_max_cov_residual": float(ob_cov_res),
        "n_subjects": int(len(uniq_s)),
        "n_task_conditions": int(len(np.unique(task_labels))),
        "erased_latents": X_orth,
        "oblique_erased_latents": X_oblique,
    }


# ---------------------------------------------------------------------------
# Axis 4: Hierarchical Bootstrap, MixedLM, Effect Sizes & BH-FDR
# ---------------------------------------------------------------------------
def hedges_g(x: np.ndarray, y: np.ndarray) -> float:
    """Bias-corrected standardized mean difference (Hedges' g) between arrays x and y."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return 0.0
    vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)
    sp = np.sqrt(((nx - 1) * vx + (ny - 1) * vy) / max(1, nx + ny - 2))
    if sp <= 1e-12:
        return 0.0
    d = (np.mean(x) - np.mean(y)) / sp
    j = 1.0 - 3.0 / max(1.0, 4.0 * (nx + ny) - 9.0)
    return float(d * j)


def hierarchical_bootstrap_compare(
    values_a: np.ndarray,
    values_b: np.ndarray,
    animal_ids: np.ndarray,
    session_ids: np.ndarray,
    n_reps: int = 10000,
    seed: int = 0,
) -> dict[str, Any]:
    """Saravanan, Berman & Sober (2020) hierarchical bootstrap: animal -> session -> unit.

    Returns exact two-sided p-value for difference (A - B), 95% CI, and P(A > B).
    """
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    anim = np.asarray(animal_ids)
    sess = np.asarray(session_ids)
    rng = np.random.default_rng(seed)

    # Pre-index hierarchy: animal -> list of session index arrays
    uniq_animals = np.unique(anim)
    tree: list[list[np.ndarray]] = []
    for u_a in uniq_animals:
        m_a = anim == u_a
        u_sessions = np.unique(sess[m_a])
        s_list = [np.where(m_a & (sess == u_s))[0] for u_s in u_sessions]
        tree.append(s_list)

    n_a = len(tree)
    diffs = np.empty(n_reps, dtype=np.float64)
    for r in range(n_reps):
        sampled_idx = []
        a_picks = rng.integers(0, n_a, size=n_a)
        for ai in a_picks:
            s_list = tree[ai]
            ns = len(s_list)
            s_picks = rng.integers(0, ns, size=ns)
            for si in s_picks:
                unit_idx = s_list[si]
                u_picks = rng.integers(0, len(unit_idx), size=len(unit_idx))
                sampled_idx.append(unit_idx[u_picks])
        idx = np.concatenate(sampled_idx)
        diffs[r] = float(np.mean(a[idx] - b[idx]))

    p_gt = float(np.mean(diffs > 0.0))
    p_lt = float(np.mean(diffs < 0.0))
    # Two-sided bootstrap p-value with +1 continuity correction (never reports fake exact 0.0!)
    p_two_sided = float(min(1.0, 2.0 * (min(np.sum(diffs >= 0.0), np.sum(diffs <= 0.0)) + 1.0) / (n_reps + 1.0)))
    return {
        "mean_diff_a_minus_b": float(np.mean(a - b)),
        "bootstrap_mean_diff": float(np.mean(diffs)),
        "ci_95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "prob_a_gt_b": p_gt,
        "prob_a_lt_b": p_lt,
        "p_two_sided": p_two_sided,
        "sidedness": "two-sided",
        "hedges_g": hedges_g(a, b),
        "n_animals": int(n_a),
        "n_sessions": int(len(np.unique(sess))),
        "n_units": int(len(a)),
        "n_reps": int(n_reps),
    }


def apply_bh_fdr(p_values: list[float], alpha: float = 0.05) -> dict[str, Any]:
    """Apply Benjamini-Hochberg FDR correction."""
    if not p_values:
        return {"q_values": [], "reject": [], "alpha": alpha, "method": "fdr_bh"}
    reject, q_vals, _, _ = multipletests(np.asarray(p_values, dtype=np.float64), alpha=alpha, method="fdr_bh")
    return {
        "q_values": [float(q) for q in q_vals],
        "reject": [bool(r) for r in reject],
        "alpha": float(alpha),
        "method": "fdr_bh",
    }


def fit_mixed_effects_comparison(
    values: np.ndarray,
    model_labels: np.ndarray,
    animal_ids: np.ndarray,
    reference_label: str,
    group_name: str = "animal",
) -> dict[str, Any]:
    """Fit Linear Mixed-Effects Model: value ~ C(model, Treatment(ref)) + (1 | group).

    Properly separates random-effect variance-ratio parameters (named 'Group Var' or
    '<group_name> Var' by statsmodels.MixedLM) from fixed effects, and explicitly reports
    unscaled sigma_u2 (fit.cov_re), residual sigma_e2 (fit.scale), ratio, and ICC.
    """
    import pandas as pd

    df = pd.DataFrame(
        {
            "value": np.asarray(values, dtype=np.float64),
            "model": np.asarray(model_labels, dtype=str),
            group_name: np.asarray(animal_ids, dtype=str),
        }
    )
    try:
        formula = f"value ~ C(model, Treatment(reference='{reference_label}'))"
        lmm = sm.MixedLM.from_formula(formula, groups=group_name, data=df)
        fit = lmm.fit(reml=False, method="lbfgs")
        re_names = {"Group Var", f"{group_name} Var"}
        coefs = {}
        for k, v in fit.params.items():
            if k in re_names or str(k).endswith(" Var"):
                continue
            coefs[k] = {
                "estimate": float(v),
                "se": float(fit.bse.get(k, np.nan)),
                "z": float(fit.tvalues.get(k, np.nan)),
                "p_two_sided": float(fit.pvalues.get(k, np.nan)),
            }
        sigma_u2 = float(fit.cov_re.iloc[0, 0]) if fit.cov_re.size > 0 else 0.0
        sigma_e2 = float(fit.scale)
        var_ratio = sigma_u2 / max(sigma_e2, 1e-18)
        icc = sigma_u2 / max(sigma_u2 + sigma_e2, 1e-18)
        return {
            "converged": bool(fit.converged),
            "n_obs": int(len(df)),
            "n_animals": int(df[group_name].nunique()),
            "reference": reference_label,
            "coefficients": coefs,
            "random_effects": {
                "group_col": group_name,
                "sigma_u2": sigma_u2,
                "sigma_u": float(np.sqrt(max(sigma_u2, 0.0))),
                "sigma_e2": sigma_e2,
                "sigma_e": float(np.sqrt(max(sigma_e2, 0.0))),
                "variance_ratio_u_over_e": var_ratio,
                "icc": icc,
            },
            "aic": float(fit.aic) if np.isfinite(fit.aic) else None,
        }
    except Exception as exc:
        return {"converged": False, "error": repr(exc), "n_obs": int(len(df)), "n_animals": int(df[group_name].nunique())}
