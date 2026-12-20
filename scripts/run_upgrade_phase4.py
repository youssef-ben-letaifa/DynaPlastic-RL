"""Upgrade Phase 4 v2: Matched-modal multi-seed alignment, PLS + Ridge, per-animal/lab atlas,
and Prince et al. (2026) participation-ratio vs counterfactual controllability test.

Fixes Phase 4 v1 gaps:
  1. Matched modality: Cognitive checkpoints (PerceptualDecisionMaking-v0, 3 seeds)
     -> IBL Brain-wide Map (12 mice, 6 labs, strictly animal-disjoint).
     Continuous Motor checkpoints (Reacher-v4, 3 seeds)
     -> MC_Maze DANDI:000128 (182 neurons) & DANDI:000140 (142 neurons, condition-disjoint).
  2. Adds nested-CV PLSRegression alongside RidgeCV (Axis 1 complete).
  3. Computes per-mouse (12 mice) and per-lab (6 labs) alignment breakdown on IBL.
  4. Correlates input-gradient radial spectral participation ratio with closed-loop
     counterfactual control slope across all 21 motor + 21 cognitive checkpoints.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import stats
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_phase4_alignment import drive_model_on_behavior, load_trained_model
from src.neuro_alignment.alignment import (
    apply_bh_fdr,
    compute_dsa_similarity,
    compute_partial_rsa,
    fit_mixed_effects_comparison,
    hedges_g,
    identity_trap_decomposition,
    nested_disjoint_ridge_predictivity,
    spearman_brown_ceiling,
)
from src.neuro_alignment.data_loaders import load_ibl_brainwide_subset, load_mcmaze_dandi_subset
from src.neuro_alignment.surrogates import iaaft_surrogate_matrix


def nested_disjoint_pls_predictivity(
    model_latents: np.ndarray,
    neural_targets: np.ndarray,
    groups: np.ndarray,
    n_components: int = 4,
    noise_ceiling_r: float = 1.0,
) -> dict[str, Any]:
    """Fit PLSRegression strictly inside group-disjoint CV folds (scaler fit on train only!)."""
    X = np.asarray(model_latents, dtype=np.float64)
    Y = np.asarray(neural_targets, dtype=np.float64)
    g = np.asarray(groups)
    n_splits = min(5, max(2, len(np.unique(g))))
    gkf = GroupKFold(n_splits=n_splits)
    preds = np.zeros_like(Y)
    k = min(n_components, X.shape[1], Y.shape[1], 6)

    for tr, te in gkf.split(X, Y, groups=g):
        sx = StandardScaler().fit(X[tr])
        sy = StandardScaler().fit(Y[tr])
        pls = PLSRegression(n_components=k, max_iter=300)
        pls.fit(sx.transform(X[tr]), sy.transform(Y[tr]))
        preds[te] = sy.inverse_transform(pls.predict(sx.transform(X[te])))

    neuron_rs = []
    for j in range(Y.shape[1]):
        if np.std(Y[:, j]) > 1e-8 and np.std(preds[:, j]) > 1e-8:
            r = float(np.corrcoef(Y[:, j], preds[:, j])[0, 1])
            if np.isfinite(r):
                neuron_rs.append(r)
    mean_r = float(np.mean(neuron_rs)) if neuron_rs else 0.0
    return {
        "mean_r": mean_r,
        "normalized_r": float(mean_r / max(noise_ceiling_r, 1e-4)),
        "n_components": int(k),
    }


def per_animal_ibl_oof_r(
    model_latents: np.ndarray,
    neural_targets: np.ndarray,
    subject_ids: np.ndarray,
) -> dict[str, float]:
    """Leave-one-mouse-out Ridge predictivity per individual IBL mouse (strict zero leakage)."""
    from sklearn.linear_model import RidgeCV

    out = {}
    uniq = sorted(np.unique(subject_ids))
    for mouse in uniq:
        te = subject_ids == mouse
        tr = ~te
        sx = StandardScaler().fit(model_latents[tr])
        sy = StandardScaler().fit(neural_targets[tr])
        reg = RidgeCV(alphas=np.array([1.0, 10.0, 100.0, 1000.0]), fit_intercept=False)
        reg.fit(sx.transform(model_latents[tr]), sy.transform(neural_targets[tr]))
        yp = sy.inverse_transform(reg.predict(sx.transform(model_latents[te])))
        yt = neural_targets[te]
        rs = []
        for j in range(yt.shape[1]):
            if np.std(yt[:, j]) > 1e-8 and np.std(yp[:, j]) > 1e-8:
                r = float(np.corrcoef(yt[:, j], yp[:, j])[0, 1])
                if np.isfinite(r):
                    rs.append(r)
        out[str(mouse)] = float(np.mean(rs)) if rs else 0.0
    return out


def compute_control_slope(model: torch.nn.Module, seed: int = 0) -> float:
    """Compute local Jacobian predicted vs actual policy logit shift slope."""
    torch.manual_seed(seed)
    obs_p = torch.randn(24, model.obs_dim)
    h0, c0 = model.init_state(24)
    if not getattr(model, "use_lr_ncg", False):
        # Measure input-to-policy local linear sensitivity when LR-NCG is ablated
        obs_req = obs_p.clone().requires_grad_(True)
        delta_x = torch.randn_like(obs_p) * 0.1
        with torch.no_grad():
            b = model.forward_step(obs_p, h0, c0)["policy_out"]
        op = model.forward_step(obs_req, h0, c0)["policy_out"].sum(dim=-1)
        ps, ac = [], []
        for i in range(24):
            g = torch.autograd.grad(op[i], obs_req, retain_graph=True)[0][i].detach()
            ps.append(float(torch.dot(g, delta_x[i]).item()))
            with torch.no_grad():
                po = model.forward_step((obs_p + delta_x)[i : i + 1], h0[i : i + 1], c0[i : i + 1])["policy_out"].sum(dim=-1)
                ac.append(float((po - b[i].sum()).item()))
    else:
        delta_c = torch.randn(24, model.context_dim) * 0.2
        c_req = c0.clone().requires_grad_(True)
        with torch.no_grad():
            b = model.forward_step(obs_p, h0, c0)["policy_out"]
        op = model.forward_step(obs_p, h0, c_req)["policy_out"].sum(dim=-1)
        ps, ac = [], []
        for i in range(24):
            g = torch.autograd.grad(op[i], c_req, retain_graph=True)[0][i].detach()
            ps.append(float(torch.dot(g, delta_c[i]).item()))
            with torch.no_grad():
                po = model.forward_step(obs_p[i : i + 1], h0[i : i + 1], (c0 + delta_c)[i : i + 1])["policy_out"].sum(dim=-1)
                ac.append(float((po - b[i].sum()).item()))
    if np.std(ps) < 1e-10:
        return 0.0
    slope, _, _, _, _ = stats.linregress(ps, ac)
    return float(slope) if np.isfinite(slope) else 0.0


def main() -> None:
    t0 = time.perf_counter()
    ckpt_dir = ROOT / "results" / "checkpoints"
    metrics_dir = ROOT / "results" / "metrics"
    variants = (
        "dynaplastic_full",
        "ppo_gru",
        "continual_backprop",
        "c_chain",
        "fixed_cet",
        "wo_lr_ncg",
        "untrained_random_rnn",
    )
    seeds = (0, 1, 2)

    # Load datasets
    ibl_ds = load_ibl_brainwide_subset(target_mice=12, max_neurons_per_session=32, seed=0, prefer_cached=True)
    m128_ds = load_mcmaze_dandi_subset(dandiset_id="000128", bin_ms=20, max_trials=200, seed=0, prefer_cached=True)
    m140_ds = load_mcmaze_dandi_subset(dandiset_id="000140", bin_ms=20, max_trials=200, seed=0, prefer_cached=True)

    # Map IBL mouse -> lab from metadata
    mouse_to_lab = {s["subject"]: s["lab"] for s in ibl_ds.metadata["sessions_loaded"]}

    def _noise_ceiling(ds: Any) -> dict[str, float]:
        v = ds.valid_mask
        Y, cond = np.asarray(ds.neural_activity[v], dtype=np.float64), np.asarray(ds.condition_ids[v])
        ha, hb = [], []
        for c in sorted(np.unique(cond)):
            idx = np.where(cond == c)[0]
            if idx.size >= 2:
                mid = idx.size // 2
                ha.append(Y[idx[:mid]].mean(axis=0))
                hb.append(Y[idx[mid:]].mean(axis=0))
        return spearman_brown_ceiling(np.vstack(ha), np.vstack(hb))

    nc_ibl = _noise_ceiling(ibl_ds)
    nc_128 = _noise_ceiling(m128_ds)
    nc_140 = _noise_ceiling(m140_ds)

    # 1. Cognitive checkpoints (3 seeds) -> IBL Brain-wide Map (12 mice, 6 labs)
    print("=== [Phase 4 v2.1] Cognitive Models (3 seeds) -> IBL (12 mice, 6 labs) ===")
    ibl_by_variant: dict[str, dict[str, Any]] = {}
    per_mouse_rows = []
    ctrl_points = []
    v_ibl = ibl_ds.valid_mask
    Y_ibl = np.asarray(ibl_ds.neural_activity[v_ibl], dtype=np.float64)
    subj_ibl = np.asarray(ibl_ds.subject_ids[v_ibl])
    conf_ibl = np.asarray(ibl_ds.confounds[v_ibl], dtype=np.float64)
    cond_ibl = np.asarray(ibl_ds.condition_ids[v_ibl])

    for var in variants:
        r_ridge, r_pls, p_rsa, dsa_s, prs, slopes, subj_v, task_v, leace_v = [], [], [], [], [], [], [], [], []
        mouse_accum: dict[str, list[float]] = {m: [] for m in sorted(np.unique(subj_ibl))}
        for sd in seeds:
            p = ckpt_dir / f"cognitive_PerceptualDecisionMaking-v0_{var}_seed{sd}.pt"
            if not p.exists():
                continue
            model, _ = load_trained_model(p)
            lat, pr = drive_model_on_behavior(model, ibl_ds.behavioral_inputs, ibl_ds.session_ids, v_ibl)
            slope = compute_control_slope(model, seed=sd)
            ctrl_points.append({"suite": "cognitive", "variant": var, "seed": sd, "participation_ratio": pr, "control_slope": slope})

            enc_r = nested_disjoint_ridge_predictivity(lat, Y_ibl, groups=subj_ibl, noise_ceiling_r=nc_ibl["upper_ceiling_r"])
            enc_p = nested_disjoint_pls_predictivity(lat, Y_ibl, groups=subj_ibl, noise_ceiling_r=nc_ibl["upper_ceiling_r"])
            rsa = compute_partial_rsa(lat, Y_ibl, confounds=conf_ibl, max_samples=250, seed=sd)
            dsa = compute_dsa_similarity(lat, Y_ibl, n_pcs=8)
            idt = identity_trap_decomposition(lat, subject_ids=subj_ibl, task_labels=cond_ibl)
            del idt["erased_latents"]
            pm = per_animal_ibl_oof_r(lat, Y_ibl, subj_ibl)
            for m, mv in pm.items():
                mouse_accum[m].append(mv)
                per_mouse_rows.append({"variant": var, "seed": sd, "mouse": m, "lab": mouse_to_lab.get(m, "unknown"), "oof_r": mv})

            r_ridge.append(enc_r["mean_r"])
            r_pls.append(enc_p["mean_r"])
            p_rsa.append(rsa["partial_rsa_spearman"])
            dsa_s.append(dsa["dsa_similarity"])
            prs.append(pr)
            slopes.append(slope)
            subj_v.append(idt["subject_var_frac"])
            task_v.append(idt["task_var_frac"])
            leace_v.append(idt["leace_task_var_frac"])

            # IAAFT surrogate once for dynaplastic_full seed 0
            if var == "dynaplastic_full" and sd == 0:
                ia_lat = iaaft_surrogate_matrix(lat, seed=777, n_iter=25)
                ia_er = nested_disjoint_ridge_predictivity(ia_lat, Y_ibl, groups=subj_ibl, noise_ceiling_r=nc_ibl["upper_ceiling_r"])
                ia_ep = nested_disjoint_pls_predictivity(ia_lat, Y_ibl, groups=subj_ibl, noise_ceiling_r=nc_ibl["upper_ceiling_r"])
                ia_rsa = compute_partial_rsa(ia_lat, Y_ibl, confounds=conf_ibl, max_samples=250, seed=1)
                ia_dsa = compute_dsa_similarity(ia_lat, Y_ibl, n_pcs=8)
                ia_id = identity_trap_decomposition(ia_lat, subject_ids=subj_ibl, task_labels=cond_ibl)
                del ia_id["erased_latents"]
                ibl_by_variant["iaaft_surrogate"] = {
                    "ridge_mean_r": ia_er["mean_r"],
                    "ridge_std_r": 0.0,
                    "pls_mean_r": ia_ep["mean_r"],
                    "partial_rsa": ia_rsa["partial_rsa_spearman"],
                    "dsa": ia_dsa["dsa_similarity"],
                    "subject_var_frac": ia_id["subject_var_frac"],
                    "task_var_frac": ia_id["task_var_frac"],
                    "leace_task_var_frac": ia_id["leace_task_var_frac"],
                    "per_mouse_mean_r": per_animal_ibl_oof_r(ia_lat, Y_ibl, subj_ibl),
                }

        ibl_by_variant[var] = {
            "ridge_mean_r": float(np.mean(r_ridge)),
            "ridge_std_r": float(np.std(r_ridge)),
            "pls_mean_r": float(np.mean(r_pls)),
            "pls_std_r": float(np.std(r_pls)),
            "partial_rsa": float(np.mean(p_rsa)),
            "dsa": float(np.mean(dsa_s)),
            "participation_ratio": float(np.mean(prs)),
            "control_slope": float(np.mean(slopes)),
            "subject_var_frac": float(np.mean(subj_v)),
            "task_var_frac": float(np.mean(task_v)),
            "leace_task_var_frac": float(np.mean(leace_v)),
            "per_mouse_mean_r": {m: float(np.mean(vals)) for m, vals in mouse_accum.items()},
        }

    # Proper per-animal MixedLM on leave-one-mouse-out scores (n=12 mice x 7 variants, ZERO pseudoreplication!)
    vals_m = np.array([r["oof_r"] for r in per_mouse_rows if r["seed"] == 0])
    mods_m = np.array([r["variant"] for r in per_mouse_rows if r["seed"] == 0])
    anim_m = np.array([r["mouse"] for r in per_mouse_rows if r["seed"] == 0])
    ibl_lmm = fit_mixed_effects_comparison(vals_m, mods_m, anim_m, reference_label="dynaplastic_full")

    # 2. MATCHED-MODAL: Continuous Motor checkpoints (Reacher-v4, 3 seeds) -> MC_Maze (182 & 142 neurons)
    print("=== [Phase 4 v2.2] Motor Models (Reacher-v4, 3 seeds) -> MC_Maze 000128 & 000140 ===")
    def _eval_motor_on_mcmaze(ds: Any, nc: dict[str, float]) -> dict[str, Any]:
        vm = ds.valid_mask
        Y = np.asarray(ds.neural_activity[vm], dtype=np.float64)
        cond = np.asarray(ds.condition_ids[vm])
        conf = np.asarray(ds.confounds[vm], dtype=np.float64)
        res_by_v: dict[str, Any] = {}
        for var in variants:
            rr, rp, prsa, dsas, prs, sls = [], [], [], [], [], []
            for sd in seeds:
                p = ckpt_dir / f"motor_Reacher-v4_{var}_seed{sd}.pt"
                if not p.exists():
                    continue
                model, _ = load_trained_model(p)
                lat, pr = drive_model_on_behavior(model, ds.behavioral_inputs, ds.session_ids, vm)
                slope = compute_control_slope(model, seed=sd)
                if ds.name == "mcmaze_000128":
                    ctrl_points.append({"suite": "motor", "variant": var, "seed": sd, "participation_ratio": pr, "control_slope": slope})
                er = nested_disjoint_ridge_predictivity(lat, Y, groups=cond, noise_ceiling_r=nc["upper_ceiling_r"])
                ep = nested_disjoint_pls_predictivity(lat, Y, groups=cond, noise_ceiling_r=nc["upper_ceiling_r"])
                rsa = compute_partial_rsa(lat, Y, confounds=conf, max_samples=250, seed=sd)
                dsa = compute_dsa_similarity(lat, Y, n_pcs=8)
                rr.append(er["mean_r"])
                rp.append(ep["mean_r"])
                prsa.append(rsa["partial_rsa_spearman"])
                dsas.append(dsa["dsa_similarity"])
                prs.append(pr)
                sls.append(slope)

                if var == "dynaplastic_full" and sd == 0:
                    ia_lat = iaaft_surrogate_matrix(lat, seed=888, n_iter=25)
                    ia_er = nested_disjoint_ridge_predictivity(ia_lat, Y, groups=cond, noise_ceiling_r=nc["upper_ceiling_r"])
                    ia_ep = nested_disjoint_pls_predictivity(ia_lat, Y, groups=cond, noise_ceiling_r=nc["upper_ceiling_r"])
                    ia_rsa = compute_partial_rsa(ia_lat, Y, confounds=conf, max_samples=250, seed=2)
                    ia_dsa = compute_dsa_similarity(ia_lat, Y, n_pcs=8)
                    res_by_v["iaaft_surrogate"] = {
                        "ridge_mean_r": ia_er["mean_r"],
                        "ridge_std_r": 0.0,
                        "pls_mean_r": ia_ep["mean_r"],
                        "partial_rsa": ia_rsa["partial_rsa_spearman"],
                        "dsa": ia_dsa["dsa_similarity"],
                    }

            res_by_v[var] = {
                "ridge_mean_r": float(np.mean(rr)),
                "ridge_std_r": float(np.std(rr)),
                "pls_mean_r": float(np.mean(rp)),
                "pls_std_r": float(np.std(rp)),
                "partial_rsa": float(np.mean(prsa)),
                "dsa": float(np.mean(dsas)),
                "participation_ratio": float(np.mean(prs)),
                "control_slope": float(np.mean(sls)),
            }
        return res_by_v

    mcmaze_128_motor = _eval_motor_on_mcmaze(m128_ds, nc_128)
    mcmaze_140_motor = _eval_motor_on_mcmaze(m140_ds, nc_140)

    # Prince et al. 2026 Participation Ratio vs Control Slope correlation across all 42 models
    pr_arr = np.array([c["participation_ratio"] for c in ctrl_points], dtype=np.float64)
    sl_arr = np.array([c["control_slope"] for c in ctrl_points], dtype=np.float64)
    r_pr_sl, p_pr_sl = stats.spearmanr(pr_arr, sl_arr)

    # Per-lab summary on IBL
    lab_summary: dict[str, dict[str, float]] = {}
    labs = sorted(set(mouse_to_lab.values()))
    for var in ("dynaplastic_full", "ppo_gru", "fixed_cet", "untrained_random_rnn", "iaaft_surrogate"):
        lab_summary[var] = {}
        for lab in labs:
            mice = [m for m, lb in mouse_to_lab.items() if lb == lab]
            lab_summary[var][lab] = float(np.mean([ibl_by_variant[var]["per_mouse_mean_r"][m] for m in mice]))

    out = {
        "total_wall_clock_sec": round(time.perf_counter() - t0, 2),
        "noise_ceilings": {"ibl": nc_ibl, "mcmaze_000128": nc_128, "mcmaze_000140": nc_140},
        "mouse_to_lab": mouse_to_lab,
        "ibl_cognitive_3seeds": ibl_by_variant,
        "ibl_lab_summary": lab_summary,
        "ibl_per_animal_lmm": ibl_lmm,
        "mcmaze_000128_motor_3seeds": mcmaze_128_motor,
        "mcmaze_000140_motor_3seeds": mcmaze_140_motor,
        "controllability_predictor_audit": {
            "n_models": len(ctrl_points),
            "spearman_pr_vs_slope": float(r_pr_sl) if np.isfinite(r_pr_sl) else 0.0,
            "p_two_sided": float(p_pr_sl) if np.isfinite(p_pr_sl) else 1.0,
            "points": ctrl_points,
        },
    }
    out_path = metrics_dir / "phase4_v2_matched_modal.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"=== Phase 4 v2 COMPLETE in {out['total_wall_clock_sec']:.1f}s -> {out_path} ===")


if __name__ == "__main__":
    main()
