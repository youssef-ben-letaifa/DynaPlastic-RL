"""DynaPlastic-RL v2 Stats, Oblique LEACE, Subspace Lesion & Within-Animal Audit.

Directly addresses all statistical & causal critiques from the editorial review:
  1. Fixed LMM on 3-seed per-mouse means (n=84, 12 mice x 7 variants) separating
     'animal Var' ratio from fixed effects and reporting true sigma_u2, sigma_e2, ICC.
  2. Exact whitening-aware oblique LEACE (Belrose et al., 2023) vs. orthogonal
     subject-mean subspace erasure on all 12 real IBL mice (3 seeds per variant).
  3. Within-animal cross-trial Ridge r alongside 5-fold GroupKFold and LOMO (11->1)
     to separate sample-size deficiency from subject-identity shortcuts.
  4. Causal PCA-subspace ablation on Reacher-v4 (2.0x mass) tracking BOTH shifted return
     AND mean squared action torque ||a||^2 to test the disinhibition / torque-damping hypothesis.
  5. Truncated-BPTT vs. eligibility-trace variance/bias curve across delays T in {10,50,100,250}.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_phase4_alignment import drive_model_on_behavior, load_trained_model
from src.algorithms.dp_cet import compute_exact_bptt_delay_alignment
from src.envs.motor_suite import MotorRegimeSpec, NonStationaryMotorWrapper
from src.neuro_alignment.alignment import (
    fit_mixed_effects_comparison,
    identity_trap_decomposition,
    nested_disjoint_ridge_predictivity,
)
from src.neuro_alignment.data_loaders import load_ibl_brainwide_subset


def _within_animal_ridge_r(X: np.ndarray, Y: np.ndarray, subj: np.ndarray) -> dict[str, Any]:
    """5-fold trial-disjoint Ridge r fit STRICTLY within each individual mouse."""
    per_mouse: dict[str, float] = {}
    for m in sorted(np.unique(subj)):
        mask = subj == m
        Xm, Ym = X[mask], Y[mask]
        if Xm.shape[0] < 10:
            continue
        kf = KFold(n_splits=min(5, Xm.shape[0] // 2), shuffle=False)
        preds = np.zeros_like(Ym)
        for tr, te in kf.split(Xm):
            sx = StandardScaler().fit(Xm[tr])
            sy = StandardScaler().fit(Ym[tr])
            reg = RidgeCV(alphas=np.array([1.0, 10.0, 100.0, 1000.0]), fit_intercept=False)
            reg.fit(sx.transform(Xm[tr]), sy.transform(Ym[tr]))
            preds[te] = sy.inverse_transform(reg.predict(sx.transform(Xm[te])))
        rs = []
        for j in range(Ym.shape[1]):
            if np.std(Ym[:, j]) > 1e-8 and np.std(preds[:, j]) > 1e-8:
                r = float(np.corrcoef(Ym[:, j], preds[:, j])[0, 1])
                if np.isfinite(r):
                    rs.append(r)
        per_mouse[str(m)] = float(np.mean(rs)) if rs else 0.0
    vals = list(per_mouse.values())
    return {"mean_r": float(np.mean(vals)), "std_r": float(np.std(vals)), "per_mouse": per_mouse}


def _reacher_pca_torque_ablation(ckpt_path: Path, seed: int = 0) -> dict[str, Any]:
    """Test whether Reacher-v4 2.0x mass return rises under silencing due to torque damping."""
    model, _ = load_trained_model(ckpt_path)
    spec_2x = MotorRegimeSpec(regime_id=3, mass_scale=2.0, friction_scale=1.6, fatigue_rate=0.016, motor_noise_std=0.05, signal_dep_noise=0.09)
    env = NonStationaryMotorWrapper(env_id="Reacher-v4", fixed_regime=spec_2x, seed=seed + 77)
    try:
        # Step 1: Collect intact hidden-state activations to compute top PCs and top active units
        hs = []
        obs, _ = env.reset(seed=seed + 77)
        h, ctx = model.init_state(1)
        for _ in range(250):
            with torch.no_grad():
                out = model.forward_step(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0), h, ctx)
                hs.append(out["h_next"].squeeze(0).numpy())
                a = out["policy_out"].squeeze(0).numpy()
                obs, rew, term, trunc, _ = env.step(a)
                td = torch.tensor([float(rew)]) - out["value"].detach()
                unc = out["quantiles"].detach().std(dim=-1) if getattr(model, "use_distributional_critic", False) else td.abs()
                h = out["h_next"].detach() * (0.0 if (term or trunc) else 1.0)
                ctx = model.update_tonic_context(ctx.detach(), td, torch.tensor([float(rew)]), unc)
                if term or trunc:
                    obs, _ = env.reset()
        H = np.asarray(hs, dtype=np.float64)
        mean_abs_h = np.mean(np.abs(H), axis=0)
        top_units = np.argsort(mean_abs_h)[::-1][:8].copy()
        Hc = H - H.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(Hc, full_matrices=False)
        top_pcs = torch.as_tensor(vt[:8].copy(), dtype=torch.float32)  # [8, H]
        rng = np.random.default_rng(seed + 13)
        rand_idx = rng.choice(vt.shape[0], size=8, replace=False)
        rand_pcs = torch.as_tensor(vt[rand_idx].copy(), dtype=torch.float32)

        def _eval_mode(mode: str, frac: float) -> dict[str, float]:
            k = int(round(frac * 8))
            rets, a2s, dists = [], [], []
            for ep in range(4):
                o, _ = env.reset(seed=seed + 300 + ep * 19)
                he, ctxe = model.init_state(1)
                er, sq_list, d_list = 0.0, [], []
                rmask = None
                if mode == "top_units" and k > 0:
                    rmask = torch.ones(1, model.hidden_size)
                    rmask[0, top_units[:k]] = 0.0
                for _ in range(50):
                    with torch.no_grad():
                        ot = torch.as_tensor(o, dtype=torch.float32).unsqueeze(0)
                        if mode in ("top_pcs", "rand_pcs") and k > 0:
                            P = top_pcs[:k] if mode == "top_pcs" else rand_pcs[:k]
                            out = model.forward_step(ot, he, ctxe)
                            # Project out top/random k PC directions from recurrent state
                            hr = out["h_next"]
                            hr_ab = hr - (hr @ P.T) @ P
                            if model.ncg is not None:
                                hm, _ = model.ncg(hr_ab, ctxe)
                            else:
                                hm = hr_ab
                            a_t = model.policy_head(hm)
                            a = a_t.squeeze(0).numpy()
                            h_next = hr_ab
                        else:
                            out = model.forward_step(ot, he, ctxe, lesion_recurrent_mask=rmask)
                            a = out["policy_out"].squeeze(0).numpy()
                            h_next = out["h_next"]
                        a_clip = np.clip(a, env.action_space.low, env.action_space.high)
                        sq_list.append(float(np.sum(a_clip ** 2)))
                        o, r_v, te, tre, info_e = env.step(a_clip)
                        if "reward_dist" in info_e:
                            d_list.append(float(abs(info_e["reward_dist"])))
                        er += float(r_v)
                        td = torch.tensor([float(r_v)]) - out["value"].detach()
                        unc = out["quantiles"].detach().std(dim=-1) if getattr(model, "use_distributional_critic", False) else td.abs()
                        he = h_next.detach() * (0.0 if (te or tre) else 1.0)
                        ctxe = model.update_tonic_context(ctxe.detach(), td, torch.tensor([float(r_v)]), unc)
                        if te or tre:
                            break
                rets.append(er)
                a2s.append(float(np.mean(sq_list)))
                if d_list:
                    dists.append(float(np.mean(d_list)))
            return {
                "fraction": float(frac),
                "shifted_return": float(np.mean(rets)),
                "mean_action_sq_norm": float(np.mean(a2s)),
                "mean_tip_dist": float(np.mean(dists)) if dists else float("nan"),
            }

        curves = {}
        for mode in ("top_units", "top_pcs", "rand_pcs"):
            curves[mode] = [_eval_mode(mode, fr) for fr in (0.0, 0.25, 0.5, 0.75, 1.0)]
        return curves
    finally:
        env.close()


def main() -> None:
    t0 = time.perf_counter()
    metrics_dir = ROOT / "results" / "metrics"
    ckpt_dir = ROOT / "results" / "checkpoints"

    # 1. Fixed LMM comparing 3-seed per-mouse means vs legacy seed-0 fit
    p4v2 = json.loads((metrics_dir / "phase4_v2_matched_modal.json").read_text(encoding="utf-8"))
    variants_ibl = (
        "dynaplastic_full",
        "ppo_gru",
        "continual_backprop",
        "c_chain",
        "fixed_cet",
        "wo_lr_ncg",
        "untrained_random_rnn",
    )
    vals_3s, mods_3s, anims_3s = [], [], []
    for var in variants_ibl:
        pm = p4v2["ibl_cognitive_3seeds"][var]["per_mouse_mean_r"]
        for subj, r_val in pm.items():
            vals_3s.append(float(r_val))
            mods_3s.append(var)
            anims_3s.append(subj)
    lmm_3seed = fit_mixed_effects_comparison(
        np.asarray(vals_3s), np.asarray(mods_3s), np.asarray(anims_3s), reference_label="dynaplastic_full", group_name="animal"
    )
    legacy_lmm = p4v2["ibl_per_animal_lmm"]
    legacy_ratio = float(legacy_lmm["coefficients"].get("animal Var", {}).get("estimate", np.nan))
    legacy_icc = legacy_ratio / (1.0 + legacy_ratio) if np.isfinite(legacy_ratio) else float("nan")

    # 2. Orthogonal vs Exact Oblique LEACE + Within-animal vs GroupKFold on real IBL (12 mice, 3 seeds)
    ibl_ds = load_ibl_brainwide_subset(target_mice=12, max_neurons_per_session=32, seed=0, prefer_cached=True)
    vm = ibl_ds.valid_mask
    Y_ibl = np.asarray(ibl_ds.neural_activity[vm], dtype=np.float64)
    subj_ibl = np.asarray(ibl_ds.subject_ids[vm])
    task_ibl = np.asarray(ibl_ds.condition_ids[vm])

    leace_comp: dict[str, Any] = {}
    within_vs_cross: dict[str, Any] = {}
    for var in ("dynaplastic_full", "fixed_cet", "ppo_gru", "untrained_random_rnn"):
        orth_ret, obl_ret, obl_cov, svf, tvf = [], [], [], [], []
        wa_rs, gkf_rs = [], []
        for sd in (0, 1, 2):
            p = ckpt_dir / f"cognitive_PerceptualDecisionMaking-v0_{var}_seed{sd}.pt"
            if not p.exists():
                continue
            model, _ = load_trained_model(p)
            lat, _ = drive_model_on_behavior(model, ibl_ds.behavioral_inputs, ibl_ds.session_ids, vm)
            dec = identity_trap_decomposition(lat, subj_ibl, task_ibl)
            svf.append(dec["subject_var_frac"])
            tvf.append(dec["task_var_frac"])
            orth_ret.append(dec["orthogonal_retained_task_ratio"])
            obl_ret.append(dec["oblique_leace_retained_task_ratio"])
            obl_cov.append(dec["oblique_leace_max_cov_residual"])
            wa = _within_animal_ridge_r(lat, Y_ibl, subj_ibl)
            gkf = nested_disjoint_ridge_predictivity(lat, Y_ibl, groups=subj_ibl, alphas=(1.0, 10.0, 100.0, 1000.0))
            wa_rs.append(wa["mean_r"])
            gkf_rs.append(gkf["mean_r"])
        leace_comp[var] = {
            "subject_var_frac": float(np.mean(svf)),
            "task_var_frac": float(np.mean(tvf)),
            "orthogonal_retained_task_ratio": float(np.mean(orth_ret)),
            "oblique_leace_retained_task_ratio": float(np.mean(obl_ret)),
            "oblique_leace_max_cov_residual": float(np.mean(obl_cov)),
        }
        within_vs_cross[var] = {
            "within_animal_5fold_r": float(np.mean(wa_rs)),
            "group_kfold_5fold_r": float(np.mean(gkf_rs)),
            "lomo_11to1_mean_r": float(np.mean(list(p4v2["ibl_cognitive_3seeds"][var]["per_mouse_mean_r"].values()))),
        }

    # 3. Causal PCA-subspace ablation + torque-damping check on Reacher-v4 2.0x mass (3 seeds)
    pca_curves_seeds = [
        _reacher_pca_torque_ablation(ckpt_dir / f"motor_Reacher-v4_dynaplastic_full_seed{sd}.pt", seed=sd)
        for sd in (0, 1, 2)
    ]
    pca_ablation_mean: dict[str, list[dict[str, float]]] = {}
    for mode in ("top_units", "top_pcs", "rand_pcs"):
        pca_ablation_mean[mode] = []
        for fi in range(5):
            pca_ablation_mean[mode].append(
                {
                    "fraction": pca_curves_seeds[0][mode][fi]["fraction"],
                    "shifted_return_mean": float(np.mean([s[mode][fi]["shifted_return"] for s in pca_curves_seeds])),
                    "shifted_return_std": float(np.std([s[mode][fi]["shifted_return"] for s in pca_curves_seeds])),
                    "mean_action_sq_norm": float(np.mean([s[mode][fi]["mean_action_sq_norm"] for s in pca_curves_seeds])),
                    "mean_tip_dist": float(np.mean([s[mode][fi]["mean_tip_dist"] for s in pca_curves_seeds])),
                }
            )

    # 4. Exact-BPTT bias-variance decomposition across T in {10, 50, 100, 250} (20 seeds)
    bptt_audit = {}
    for d in (10, 50, 100, 250):
        rows = [compute_exact_bptt_delay_alignment(hidden_size=48, delay=d, seed=sd) for sd in range(20)]
        bptt_audit[str(d)] = {}
        for k in ("gae_cosine", "fixed_cet_cosine", "dp_cet_cosine"):
            arr = np.array([r[k] for r in rows], dtype=np.float64)
            bptt_audit[str(d)][k] = {
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "abs_mean": float(np.mean(np.abs(arr))),
                "frac_negative": float(np.mean(arr < 0.0)),
                "frac_below_minus_half": float(np.mean(arr < -0.5)),
            }

    out = {
        "total_wall_clock_sec": round(time.perf_counter() - t0, 2),
        "lmm_audit": {
            "legacy_seed0_bug_note": "statsmodels names random-intercept variance ratio '<group> Var' (sigma_u^2 / sigma_e^2), not raw sigma_u^2; legacy run also used seed==0 only.",
            "legacy_seed0_aic": legacy_lmm["aic"],
            "legacy_seed0_ratio": legacy_ratio,
            "legacy_seed0_implied_icc": legacy_icc,
            "fixed_3seed_mean_lmm": lmm_3seed,
        },
        "leace_orthogonal_vs_oblique_ibl": leace_comp,
        "ibl_within_vs_cross_animal": within_vs_cross,
        "reacher_2x_subspace_torque_ablation": pca_ablation_mean,
        "bptt_bias_variance_20seeds": bptt_audit,
    }
    (metrics_dir / "v2_stats_and_leace_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== V2 STATS AUDIT READOUT ===")
    re3 = lmm_3seed["random_effects"]
    print(f"Fixed 3-seed LMM: sigma_u2={re3['sigma_u2']:.6f}, sigma_e2={re3['sigma_e2']:.6f}, ratio={re3['variance_ratio_u_over_e']:.3f}, ICC={re3['icc']:.4f}, AIC={lmm_3seed['aic']:.2f}")
    print("LEACE (Orthogonal vs Oblique) on IBL:")
    for k, v in leace_comp.items():
        print(f"  {k:22s}: orth_ret={v['orthogonal_retained_task_ratio']:.4f}, obl_ret={v['oblique_leace_retained_task_ratio']:.4f}, max_cov_res={v['oblique_leace_max_cov_residual']:.2e}")
    print("IBL Within-Animal vs 5-Fold GroupKFold vs LOMO (11->1):")
    for k, v in within_vs_cross.items():
        print(f"  {k:22s}: within={v['within_animal_5fold_r']:+.4f}, gkf5={v['group_kfold_5fold_r']:+.4f}, lomo={v['lomo_11to1_mean_r']:+.4f}")
    print("Reacher-v4 2.0x mass torque-damping ablation:")
    for mode, pts in pca_ablation_mean.items():
        print(f"  {mode:10s}: 0%->ret={pts[0]['shifted_return_mean']:.2f} ||a||2={pts[0]['mean_action_sq_norm']:.3f} dist={pts[0]['mean_tip_dist']:.3f} | 100%->ret={pts[-1]['shifted_return_mean']:.2f} ||a||2={pts[-1]['mean_action_sq_norm']:.3f} dist={pts[-1]['mean_tip_dist']:.3f}")
    print(f"Done in {out['total_wall_clock_sec']:.1f}s -> v2_stats_and_leace_audit.json")


if __name__ == "__main__":
    main()
