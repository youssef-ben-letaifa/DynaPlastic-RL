"""Upgrade Study: Deep-horizon continual RL, DP-CET cascade order ablation, and per-task CSV.

Fixes key Phase 3 depth limitations:
  1. Runs 3.5x deeper continual streams (56 rollouts, higher exploration entropy_coef=0.04
     on cognitive tasks to prevent conservative fixation collapse) logging FULL per-rollout
     plasticity trajectories (return, effective rank, dead-unit frac, readiness, L2 norm, churn).
  2. Runs DP-CET cascade order ablation n in {1, 2, 3, 4} x reward delays T in {10, 50, 100, 250}
     comparing Gamma cascades vs. exponential (n=1) eligibility traces directly.
  3. Exports clean per_task_summary.csv across all 6 original Phase 3 tasks x all variants.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")


def _worker_init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    import torch

    torch.set_num_threads(1)


def _run_deep_job(job: dict[str, Any]) -> dict[str, Any]:
    _worker_init()
    import torch

    from src.algorithms.dynaplastic_rl import AgentConfig, DynaPlasticAgent
    from src.envs.cognitive_suite import NonStationaryNeuroGymEnv
    from src.envs.motor_suite import MotorRegimeSpec, NonStationaryMotorWrapper, compute_plasticity_score, compute_transfer_gap
    from src.evaluation.rliable_eval import compute_recovery_half_life
    from src.utils.seeding import set_global_seed

    suite = job["suite"]
    env_name = job["env_name"]
    variant = job["variant"]
    seed = int(job["seed"])
    cascade_order = int(job.get("cascade_order", 3))
    reward_delay = int(job.get("reward_delay", 0))
    n_rollouts = int(job["n_rollouts"])
    rollout_len = int(job["rollout_len"])
    ppo_epochs = int(job["ppo_epochs"])
    entropy_coef = float(job["entropy_coef"])
    lr = float(job["lr"])
    save_ckpt = bool(job.get("save_ckpt", False))

    set_global_seed(seed)
    t0 = time.perf_counter()

    if suite == "cognitive":
        env = NonStationaryNeuroGymEnv(
            task_name=env_name,
            episodes_per_regime=int(job["episodes_per_regime"]),
            max_episode_steps=int(job["max_episode_steps"]),
            reward_delay=reward_delay,
            rule_reversal=True,
            coherence_drift=True,
            obs_pad_dim=6,
            act_pad_dim=4,
            seed=seed,
        )
        is_discrete = True
        obs_dim, act_dim = env.obs_dim, env.act_dim
    else:
        env = NonStationaryMotorWrapper(
            env_id=env_name,
            episodes_per_regime=int(job["episodes_per_regime"]),
            seed=seed,
        )
        is_discrete = False
        obs_dim = int(np.prod(env.observation_space.shape))
        act_dim = int(np.prod(env.action_space.shape))

    cfg = AgentConfig(
        variant=variant,
        hidden_size=96,
        lr=lr,
        churn_coef=0.1 if variant in ("dynaplastic_full", "wo_dp_cet", "wo_lr_ncg", "c_chain") else 0.0,
        entropy_coef=entropy_coef,
        rollout_len=rollout_len,
        ppo_epochs=ppo_epochs,
        cascade_order=cascade_order,
        seed=seed,
    )
    ref_p = DynaPlasticAgent(obs_dim, act_dim, is_discrete=is_discrete, cfg=AgentConfig(variant="dynaplastic_full", hidden_size=96)).count_parameters()
    agent = DynaPlasticAgent(obs_dim, act_dim, is_discrete=is_discrete, cfg=cfg, match_target_params=ref_p)

    obs, info = env.reset(seed=seed)
    h, ctx = agent.model.init_state(1)
    if agent.cet_bank is not None:
        agent.cet_bank.reset_state(num_envs=1)

    traj_return, traj_eff_rank, traj_readiness, traj_dead, traj_wl2, traj_churn = [], [], [], [], [], []
    ep_returns, ep_regimes = [], []
    ep_ret = 0.0
    ep_regime = int(info.get("regime_id", 0))
    step_rewards_window: list[float] = []

    try:
        for r_idx in range(n_rollouts):
            obs_b, act_b, lp_b, rew_b, don_b, val_b = [], [], [], [], [], []
            alpha_b, sal_b = [], []
            init_h = h.detach().clone()
            init_ctx = ctx.detach().clone()
            r_rews = 0.0
            for _ in range(rollout_len):
                act_np, out = agent.act(obs, h, ctx, deterministic=False)
                act_step = int(act_np[0]) if is_discrete else act_np[0]
                nxt_obs, rew, term, trunc, info = env.step(act_step)
                done = bool(term or trunc)
                ep_ret += float(rew)
                r_rews += float(rew)

                obs_b.append(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
                act_b.append(torch.as_tensor(act_np, dtype=torch.long if is_discrete else torch.float32))
                lp_b.append(out["log_prob"].detach())
                rew_b.append(torch.tensor([float(rew)], dtype=torch.float32))
                don_b.append(torch.tensor([float(done)], dtype=torch.float32))
                val_b.append(out["value"].detach())

                td_est = torch.tensor([float(rew)], dtype=torch.float32) - out["value"].detach()
                if agent.cet_bank is not None:
                    surp = agent.model.value_head.rpe_surprise(out["quantiles"], td_est) if agent.flags["use_distributional"] else td_est.abs()
                    alpha_t, sal_t = agent.cet_bank.modulate(surp)
                    alpha_b.append(alpha_t.detach())
                    sal_b.append(sal_t.detach())
                    unc = out["quantiles"].detach().std(dim=-1) if agent.flags["use_distributional"] else td_est.abs()
                else:
                    alpha_b.append(torch.tensor([agent.cfg.cascade_alpha_base], dtype=torch.float32))
                    sal_b.append(torch.tensor([0.5], dtype=torch.float32))
                    unc = td_est.abs()

                done_t = torch.tensor([float(done)], dtype=torch.float32)
                h = out["h_next"].detach() * (1.0 - done_t.view(-1, 1))
                ctx = agent.model.update_tonic_context(ctx.detach(), td_est, torch.tensor([float(rew)]), unc, done_mask=done_t)

                if done:
                    ep_returns.append(ep_ret)
                    ep_regimes.append(ep_regime)
                    ep_ret = 0.0
                    obs, info_r = env.reset()
                    ep_regime = int(info_r.get("regime_id", 0))
                else:
                    obs = nxt_obs

            with torch.no_grad():
                _, n_out = agent.act(obs, h, ctx, deterministic=False)
                next_value = n_out["value"].detach()
            rollout = {
                "obs": torch.stack(obs_b, dim=0),
                "actions": torch.stack(act_b, dim=0),
                "log_probs": torch.stack(lp_b, dim=0),
                "rewards": torch.stack(rew_b, dim=0),
                "dones": torch.stack(don_b, dim=0),
                "values": torch.stack(val_b, dim=0),
                "next_value": next_value,
                "init_h": init_h,
                "init_ctx": init_ctx,
                "alpha_seq": torch.stack(alpha_b, dim=0),
                "salience_seq": torch.stack(sal_b, dim=0),
            }
            st = agent.update_from_rollout(rollout)
            traj_return.append(float(r_rews))
            traj_eff_rank.append(float(st["effective_rank"]))
            traj_readiness.append(float(st["readiness"]))
            traj_dead.append(float(st["dead_unit_frac"]))
            traj_wl2.append(float(st["weight_l2_norm"]))
            traj_churn.append(float(st["churn"]))
    finally:
        env.close()

    # Measure greedy action diversity on cognitive deep run (diagnoses fixation collapse!)
    greedy_non_fix_frac = None
    greedy_return = None
    if suite == "cognitive" and job.get("eval_greedy", False):
        ev = NonStationaryNeuroGymEnv(task_name=env_name, episodes_per_regime=20, max_episode_steps=48, obs_pad_dim=6, act_pad_dim=4, seed=seed + 700)
        non_fix = 0
        tot_s = 0
        g_rets = []
        try:
            for ep in range(8):
                oo, _ = ev.reset(seed=seed + 700 + ep)
                hh, cc = agent.model.init_state(1)
                er = 0.0
                for _ in range(48):
                    a_np, out = agent.act(oo, hh, cc, deterministic=True)
                    a = int(a_np[0])
                    if a != 0:
                        non_fix += 1
                    tot_s += 1
                    oo, rr, term, trunc, _ = ev.step(a)
                    er += float(rr)
                    hh = out["h_next"].detach()
                    td = torch.tensor([float(rr)]) - out["value"].detach()
                    unc = out["quantiles"].detach().std(dim=-1) if agent.flags["use_distributional"] else td.abs()
                    cc = agent.model.update_tonic_context(cc.detach(), td, torch.tensor([float(rr)]), unc)
                    if term or trunc:
                        break
                g_rets.append(er)
        finally:
            ev.close()
        greedy_non_fix_frac = float(non_fix / max(1, tot_s))
        greedy_return = float(np.mean(g_rets))

    if save_ckpt:
        ckpt_dir = ROOT / "results" / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": agent.model.state_dict(),
                "obs_dim": obs_dim,
                "act_dim": act_dim,
                "is_discrete": is_discrete,
                "hidden_size": agent.hidden_size,
                "variant": variant,
                "seed": seed,
                "flags": agent.flags,
                "cfg": {
                    "smooth_leaky_alpha": cfg.smooth_leaky_alpha,
                    "smooth_leaky_beta": cfg.smooth_leaky_beta,
                    "smooth_leaky_variant": cfg.smooth_leaky_variant,
                    "ncg_rank": cfg.ncg_rank,
                    "n_quantiles": cfg.n_quantiles,
                },
            },
            ckpt_dir / f"deep_{suite}_{env_name}_{variant}_seed{seed}.pt",
        )

    ep_arr = np.asarray(ep_returns if ep_returns else [ep_ret], dtype=np.float64)
    reg_arr = np.asarray(ep_regimes if ep_regimes else [ep_regime], dtype=np.int64)
    n_q = max(1, len(ep_arr) // 4)
    rec = compute_recovery_half_life(ep_arr, reg_arr)
    return {
        "suite": suite,
        "env_name": env_name,
        "variant": variant,
        "cascade_order": cascade_order,
        "reward_delay": reward_delay,
        "seed": seed,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "n_episodes": int(len(ep_arr)),
        "mean_return": float(np.mean(ep_arr)),
        "final_quarter_return": float(np.mean(ep_arr[-n_q:])),
        "plasticity_score": compute_plasticity_score(ep_arr[:n_q], ep_arr[-n_q:]),
        "mean_recovery_eps": float(np.mean([e["recovery_episodes_90pct"] for e in rec])) if rec else 0.0,
        "failed_recovery_frac": float(np.mean([0.0 if e["recovered"] else 1.0 for e in rec])) if rec else 0.0,
        "greedy_non_fix_frac": greedy_non_fix_frac,
        "greedy_return": greedy_return,
        "traj_rollout_return": traj_return,
        "traj_eff_rank": traj_eff_rank,
        "traj_readiness": traj_readiness,
        "traj_dead_unit": traj_dead,
        "traj_weight_l2": traj_wl2,
        "traj_churn": traj_churn,
    }


def export_per_task_summary_csv() -> None:
    metrics_dir = ROOT / "results" / "metrics"
    cog = json.loads((metrics_dir / "phase3_cognitive_runs.json").read_text(encoding="utf-8"))
    mot = json.loads((metrics_dir / "phase3_motor_runs.json").read_text(encoding="utf-8"))
    all_rows = cog + mot
    tasks = sorted(set((r["suite"], r["env_name"]) for r in all_rows))
    out_csv = metrics_dir / "per_task_summary.csv"
    rows = []
    for suite, task in tasks:
        variants = sorted(set(r["variant"] for r in all_rows if r["env_name"] == task))
        for v in variants:
            sub = [r for r in all_rows if r["env_name"] == task and r["variant"] == v]
            fq = np.array([r["final_quarter_return"] for r in sub], dtype=np.float64)
            ps = np.array([r["plasticity_score"] for r in sub], dtype=np.float64)
            re_eps = np.array([r["mean_recovery_eps"] for r in sub], dtype=np.float64)
            s_fq = np.sort(fq)
            trim_k = max(1, len(s_fq) // 4)
            iqm = float(np.mean(s_fq[trim_k : len(s_fq) - trim_k])) if len(s_fq) > 2 * trim_k else float(np.mean(s_fq))
            rows.append(
                {
                    "suite": suite,
                    "task": task,
                    "variant": v,
                    "n_seeds": len(sub),
                    "mean_final_q_return": round(float(np.mean(fq)), 4),
                    "std_final_q_return": round(float(np.std(fq)), 4),
                    "median_final_q_return": round(float(np.median(fq)), 4),
                    "iqm_final_q_return": round(iqm, 4),
                    "bottom_10pct_return": round(float(np.percentile(fq, 10)), 4),
                    "mean_plasticity_score": round(float(np.mean(ps)), 4),
                    "mean_recovery_eps": round(float(np.mean(re_eps)), 3),
                }
            )
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Exported {len(rows)} rows -> {out_csv}")


def main() -> None:
    t0 = time.perf_counter()
    metrics_dir = ROOT / "results" / "metrics"
    export_per_task_summary_csv()

    # 1. Deep-horizon continual RL study (56 rollouts, higher entropy on cognitive to prevent fixation collapse!)
    print("=== [Upgrade 1] Deep-Horizon Continual Study (56 rollouts, full trajectories) ===")
    deep_variants = (
        "dynaplastic_full",
        "fixed_cet",
        "ppo_gru",
        "continual_backprop",
        "c_chain",
        "wo_lr_ncg",
        "untrained_random_rnn",
    )
    deep_seeds = list(range(6))
    deep_jobs = []
    for task in ("PerceptualDecisionMaking-v0", "ContextDecisionMaking-v0"):
        for v in deep_variants:
            for sd in deep_seeds:
                deep_jobs.append(
                    {
                        "suite": "cognitive",
                        "env_name": task,
                        "variant": v,
                        "seed": sd,
                        "n_rollouts": 48,
                        "rollout_len": 64,
                        "ppo_epochs": 3,
                        "episodes_per_regime": 10,
                        "max_episode_steps": 48,
                        "entropy_coef": 0.04,
                        "lr": 3e-4,
                        "eval_greedy": (task == "PerceptualDecisionMaking-v0"),
                        "save_ckpt": bool(task == "PerceptualDecisionMaking-v0" and sd == 0),
                    }
                )
    for v in deep_variants:
        for sd in deep_seeds:
            deep_jobs.append(
                {
                    "suite": "motor",
                    "env_name": "Reacher-v4",
                    "variant": v,
                    "seed": sd,
                    "n_rollouts": 40,
                    "rollout_len": 80,
                    "ppo_epochs": 3,
                    "episodes_per_regime": 12,
                    "entropy_coef": 0.005,
                    "lr": 3e-4,
                    "save_ckpt": bool(sd == 0),
                }
            )

    deep_results = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_run_deep_job, j) for j in deep_jobs]
        for i, f in enumerate(as_completed(futs), 1):
            deep_results.append(f.result())
            if i % 25 == 0 or i == len(futs):
                print(f"  Deep study progress: {i}/{len(futs)} ({time.perf_counter() - t0:.1f}s)")
    (metrics_dir / "deep_continual_study.json").write_text(json.dumps(deep_results, indent=2), encoding="utf-8")

    # 2. DP-CET Cascade Order Ablation: n in {1, 2, 3, 4} x delay T in {10, 50, 100, 250}
    print("=== [Upgrade 2] DP-CET Cascade Order Ablation (n=1,2,3,4 x T=10,50,100,250) ===")
    order_jobs = []
    for order in (1, 2, 3, 4):
        for delay in (10, 50, 100, 250):
            for sd in deep_seeds:
                order_jobs.append(
                    {
                        "suite": "cognitive",
                        "env_name": "PerceptualDecisionMaking-v0",
                        "variant": "dynaplastic_full",
                        "cascade_order": order,
                        "reward_delay": delay,
                        "seed": sd,
                        "n_rollouts": 18,
                        "rollout_len": 64,
                        "ppo_epochs": 2,
                        "episodes_per_regime": 8,
                        "max_episode_steps": max(48, min(120, delay + 20)),
                        "entropy_coef": 0.02,
                        "lr": 3e-4,
                    }
                )
    order_results = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_run_deep_job, j) for j in order_jobs]
        for i, f in enumerate(as_completed(futs), 1):
            order_results.append(f.result())
            if i % 24 == 0 or i == len(futs):
                print(f"  Order ablation progress: {i}/{len(futs)} ({time.perf_counter() - t0:.1f}s)")
    (metrics_dir / "dp_cet_order_ablation.json").write_text(json.dumps(order_results, indent=2), encoding="utf-8")

    # Compact summary stats
    order_summary = {}
    for order in (1, 2, 3, 4):
        order_summary[str(order)] = {}
        for delay in (10, 50, 100, 250):
            vals = [r["final_quarter_return"] for r in order_results if r["cascade_order"] == order and r["reward_delay"] == delay]
            order_summary[str(order)][str(delay)] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals)}

    deep_summary = {}
    for task in ("PerceptualDecisionMaking-v0", "ContextDecisionMaking-v0", "Reacher-v4"):
        deep_summary[task] = {}
        for v in deep_variants:
            sub = [r for r in deep_results if r["env_name"] == task and r["variant"] == v]
            fq = [r["final_quarter_return"] for r in sub]
            gnf = [r["greedy_non_fix_frac"] for r in sub if r["greedy_non_fix_frac"] is not None]
            gret = [r["greedy_return"] for r in sub if r["greedy_return"] is not None]
            deep_summary[task][v] = {
                "mean_final_q_return": float(np.mean(fq)),
                "std_final_q_return": float(np.std(fq)),
                "mean_plasticity_score": float(np.mean([r["plasticity_score"] for r in sub])),
                "mean_recovery_eps": float(np.mean([r["mean_recovery_eps"] for r in sub])),
                "mean_final_eff_rank": float(np.mean([r["traj_eff_rank"][-1] for r in sub])),
                "mean_greedy_non_fix_frac": float(np.mean(gnf)) if gnf else None,
                "mean_greedy_return": float(np.mean(gret)) if gret else None,
            }

    out = {
        "total_wall_clock_sec": round(time.perf_counter() - t0, 2),
        "deep_summary": deep_summary,
        "cascade_order_summary": order_summary,
    }
    (metrics_dir / "upgrade_experiments_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"=== Upgrade experiments COMPLETE in {out['total_wall_clock_sec']:.1f}s ===")


if __name__ == "__main__":
    main()
