"""Phase 3 multi-seed continual RL, ablation, and delayed-credit-assignment runner.

Executes with CPU-parallel worker processes (ProcessPoolExecutor, 1 BLAS/OMP/torch
thread per worker to prevent contention on AMD Ryzen 9 270):
  1. Fair validation hyperparameter sweep -> results/metrics/hparam_sweep.csv
  2. Suite A (4 NeuroGym non-stationary cognitive tasks) x 10 seeds x 9 recurrent variants
  3. Suite B (MuJoCo Reacher-v4 & HalfCheetah-v4 with 3CC-r fatigue, noise, 0.5x-2.0x shifts)
     x 10 seeds x (9 recurrent variants + matched SAC) + zero-shot Transfer Gap Delta(GAP_e)
  4. Delayed-credit-assignment curve T in {10, 50, 100, 250} (exact BPTT cosine + real RL)
  5. rliable stratified bootstrap verification (50,000 reps; 2,000 PoI reps)
  6. Optimization Readiness vs. Effective Rank predictive test for regime-shift recovery failure
  7. Saves trained checkpoints for Phase 4 4-axis brain-AI alignment & in-silico lesioning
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

# Configure minimal threads before heavy imports in worker processes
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


def _eval_motor_zero_shot(agent: Any, env_id: str, regime_spec: Any, n_episodes: int, seed: int, is_sac: bool = False) -> float:
    from src.envs.motor_suite import NonStationaryMotorWrapper
    import torch

    env = NonStationaryMotorWrapper(env_id=env_id, fixed_regime=regime_spec, seed=seed)
    returns = []
    try:
        for ep in range(n_episodes):
            obs, _ = env.reset(seed=seed + ep * 17)
            if not is_sac:
                h, ctx = agent.model.init_state(1)
            ep_r = 0.0
            for _ in range(1000):
                if is_sac:
                    act = agent.act(obs, deterministic=True)
                    obs, rew, term, trunc, _ = env.step(act)
                else:
                    act_np, out = agent.act(obs, h, ctx, deterministic=True)
                    obs, rew, term, trunc, _ = env.step(act_np[0])
                    td = torch.tensor([float(rew)], dtype=torch.float32) - out["value"].detach()
                    unc = out["quantiles"].detach().std(dim=-1) if agent.flags["use_distributional"] else td.abs()
                    h = out["h_next"].detach()
                    ctx = agent.model.update_tonic_context(ctx.detach(), td, torch.tensor([float(rew)]), unc)
                ep_r += float(rew)
                if term or trunc:
                    break
            returns.append(ep_r)
    finally:
        env.close()
    return float(np.mean(returns))


def run_single_recurrent_job(job: dict[str, Any]) -> dict[str, Any]:
    """Run one (suite, env_name, variant, seed) training trajectory inside a worker."""
    _worker_init()
    import torch

    from src.algorithms.dynaplastic_rl import AgentConfig, DynaPlasticAgent
    from src.envs.cognitive_suite import NonStationaryNeuroGymEnv
    from src.envs.motor_suite import MotorRegimeSpec, NonStationaryMotorWrapper, compute_plasticity_score, compute_transfer_gap
    from src.evaluation.rliable_eval import compute_recovery_half_life
    from src.utils.seeding import JSONLExperimentLogger, set_global_seed

    suite = job["suite"]
    env_name = job["env_name"]
    variant = job["variant"]
    seed = int(job["seed"])
    lr = float(job["lr"])
    churn_coef = float(job["churn_coef"])
    entropy_coef = float(job["entropy_coef"])
    hidden_size = int(job["hidden_size"])
    n_rollouts = int(job["n_rollouts"])
    rollout_len = int(job["rollout_len"])
    ppo_epochs = int(job["ppo_epochs"])
    target_params = int(job["target_params"])
    reward_delay = int(job.get("reward_delay", 0))
    save_ckpt = bool(job.get("save_ckpt", False))
    log_raw = bool(job.get("log_raw", False))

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
            obs_pad_dim=int(job.get("obs_pad_dim", 6)),
            act_pad_dim=int(job.get("act_pad_dim", 4)),
            seed=seed,
        )
        is_discrete = True
        obs_dim = env.obs_dim
        act_dim = env.act_dim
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
        hidden_size=hidden_size,
        lr=lr,
        churn_coef=churn_coef,
        entropy_coef=entropy_coef,
        rollout_len=rollout_len,
        ppo_epochs=ppo_epochs,
        seed=seed,
    )
    agent = DynaPlasticAgent(
        obs_dim=obs_dim,
        act_dim=act_dim,
        is_discrete=is_discrete,
        cfg=cfg,
        match_target_params=target_params,
    )

    logger = None
    if log_raw:
        log_path = ROOT / "results" / "raw_logs" / f"{suite}_{env_name}_d{reward_delay}_{variant}_seed{seed}.jsonl"
        logger = JSONLExperimentLogger(
            log_path,
            config={**job, "params": agent.count_parameters(), "actual_hidden": agent.hidden_size},
            seed=seed,
            repo_root=ROOT,
            source_file=__file__,
        )

    obs, info = env.reset(seed=seed)
    h, ctx = agent.model.init_state(1)
    if agent.cet_bank is not None:
        agent.cet_bank.reset_state(num_envs=1)

    ep_returns: list[float] = []
    ep_regimes: list[int] = []
    ep_accs: list[float] = []
    update_metrics: list[dict[str, float]] = []

    ep_ret = 0.0
    ep_acc_hits: list[float] = []
    ep_regime = int(info.get("regime_id", 0))

    try:
        for r_idx in range(n_rollouts):
            obs_b, act_b, lp_b, rew_b, don_b, val_b = [], [], [], [], [], []
            alpha_b, sal_b = [], []
            init_h = h.detach().clone()
            init_ctx = ctx.detach().clone()

            for _ in range(rollout_len):
                act_np, out = agent.act(obs, h, ctx, deterministic=False)
                act_step = int(act_np[0]) if is_discrete else act_np[0]
                nxt_obs, rew, term, trunc, info = env.step(act_step)
                done = bool(term or trunc)
                ep_ret += float(rew)
                if "task_correct" in info:
                    ep_acc_hits.append(float(info["task_correct"]))

                obs_b.append(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
                act_b.append(torch.as_tensor(act_np, dtype=torch.long if is_discrete else torch.float32))
                lp_b.append(out["log_prob"].detach())
                rew_b.append(torch.tensor([float(rew)], dtype=torch.float32))
                don_b.append(torch.tensor([float(done)], dtype=torch.float32))
                val_b.append(out["value"].detach())

                td_est = torch.tensor([float(rew)], dtype=torch.float32) - out["value"].detach()
                if agent.cet_bank is not None:
                    if agent.flags["use_distributional"]:
                        surp = agent.model.value_head.rpe_surprise(out["quantiles"], td_est)
                    else:
                        surp = td_est.abs()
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
                    if ep_acc_hits:
                        ep_accs.append(float(np.mean(ep_acc_hits)))
                    ep_ret = 0.0
                    ep_acc_hits = []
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
            update_metrics.append(st)
            if logger is not None and (r_idx % 5 == 0 or r_idx == n_rollouts - 1):
                logger.log_event({"event": "update", "rollout_idx": r_idx, **st})
    finally:
        env.close()

    # Zero-shot transfer gap on held-out extreme motor perturbation regime (2.5x mass, high fatigue)
    transfer_gap = None
    zero_shot_ret = None
    source_ret = None
    if suite == "motor":
        nom_spec = MotorRegimeSpec(regime_id=98, mass_scale=1.0, friction_scale=1.0, fatigue_rate=0.008, motor_noise_std=0.03, signal_dep_noise=0.05)
        unseen_spec = MotorRegimeSpec(regime_id=99, mass_scale=2.5, friction_scale=1.8, fatigue_rate=0.020, motor_noise_std=0.06, signal_dep_noise=0.10)
        source_ret = _eval_motor_zero_shot(agent, env_name, nom_spec, n_episodes=3, seed=seed + 5000, is_sac=False)
        zero_shot_ret = _eval_motor_zero_shot(agent, env_name, unseen_spec, n_episodes=3, seed=seed + 6000, is_sac=False)
        transfer_gap = compute_transfer_gap(source_ret, zero_shot_ret)

    if save_ckpt:
        ckpt_dir = ROOT / "results" / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / f"{suite}_{env_name}_{variant}_seed{seed}.pt"
        if not ckpt_path.exists():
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
                ckpt_path,
            )

    dt = time.perf_counter() - t0
    ep_arr = np.asarray(ep_returns if ep_returns else [ep_ret], dtype=np.float64)
    reg_arr = np.asarray(ep_regimes if ep_regimes else [ep_regime], dtype=np.int64)
    n_q = max(1, len(ep_arr) // 4)
    plast_score = compute_plasticity_score(ep_arr[:n_q], ep_arr[-n_q:])
    rec_events = compute_recovery_half_life(ep_arr, reg_arr)
    mean_rec_eps = float(np.mean([e["recovery_episodes_90pct"] for e in rec_events])) if rec_events else 0.0
    failed_rec_frac = float(np.mean([0.0 if e["recovered"] else 1.0 for e in rec_events])) if rec_events else 0.0

    # Aggregate plasticity diagnostics across updates
    mean_readiness = float(np.mean([m["readiness"] for m in update_metrics])) if update_metrics else 0.0
    final_readiness = float(np.mean([m["readiness"] for m in update_metrics[-max(1, len(update_metrics)//4):]])) if update_metrics else 0.0
    mean_eff_rank = float(np.mean([m["effective_rank"] for m in update_metrics])) if update_metrics else 0.0
    final_eff_rank = float(np.mean([m["effective_rank"] for m in update_metrics[-max(1, len(update_metrics)//4):]])) if update_metrics else 0.0
    mean_dead = float(np.mean([m["dead_unit_frac"] for m in update_metrics])) if update_metrics else 0.0
    final_wl2 = float(update_metrics[-1]["weight_l2_norm"]) if update_metrics else 0.0
    mean_churn = float(np.mean([m["churn"] for m in update_metrics])) if update_metrics else 0.0
    total_turnovers = float(update_metrics[-1].get("total_turnovers", 0.0)) if update_metrics else 0.0

    return {
        "suite": suite,
        "env_name": env_name,
        "reward_delay": reward_delay,
        "variant": variant,
        "seed": seed,
        "params": agent.count_parameters(),
        "hidden_size": agent.hidden_size,
        "elapsed_sec": round(dt, 3),
        "n_episodes": int(len(ep_arr)),
        "mean_return": float(np.mean(ep_arr)),
        "final_quarter_return": float(np.mean(ep_arr[-n_q:])),
        "mean_accuracy": float(np.mean(ep_accs)) if ep_accs else None,
        "plasticity_score": plast_score,
        "source_return": source_ret,
        "zero_shot_return": zero_shot_ret,
        "transfer_gap": transfer_gap,
        "mean_recovery_eps": mean_rec_eps,
        "failed_recovery_frac": failed_rec_frac,
        "mean_readiness": mean_readiness,
        "final_readiness": final_readiness,
        "mean_effective_rank": mean_eff_rank,
        "final_effective_rank": final_eff_rank,
        "mean_dead_unit_frac": mean_dead,
        "final_weight_l2_norm": final_wl2,
        "mean_churn": mean_churn,
        "total_turnovers": total_turnovers,
        "episode_returns_downsampled": [float(x) for x in ep_arr[:: max(1, len(ep_arr) // 30)]],
        "recovery_events": rec_events,
    }


def run_single_sac_job(job: dict[str, Any]) -> dict[str, Any]:
    """Run one matched-parameter SAC continuous motor baseline seed."""
    _worker_init()
    from src.algorithms.dynaplastic_rl import CompactSACAgent
    from src.envs.motor_suite import MotorRegimeSpec, NonStationaryMotorWrapper, compute_plasticity_score, compute_transfer_gap
    from src.evaluation.rliable_eval import compute_recovery_half_life
    from src.utils.seeding import set_global_seed

    env_name = job["env_name"]
    seed = int(job["seed"])
    total_steps = int(job["total_steps"])
    hidden_size = int(job["sac_hidden"])
    lr = float(job["lr"])

    set_global_seed(seed)
    t0 = time.perf_counter()
    env = NonStationaryMotorWrapper(env_id=env_name, episodes_per_regime=int(job["episodes_per_regime"]), seed=seed)
    obs_dim = int(np.prod(env.observation_space.shape))
    act_dim = int(np.prod(env.action_space.shape))
    act_lim = float(np.max(np.abs(env.action_space.high)))
    agent = CompactSACAgent(obs_dim, act_dim, action_limit=act_lim, hidden_size=hidden_size, lr=lr, seed=seed)

    ep_returns, ep_regimes = [], []
    readiness_list, rank_list = [], []
    obs, info = env.reset(seed=seed)
    ep_ret = 0.0
    ep_reg = int(info.get("regime_id", 0))
    try:
        for step in range(total_steps):
            act = env.action_space.sample() if step < 128 else agent.act(obs, deterministic=False)
            nxt, rew, term, trunc, info = env.step(act)
            done = bool(term or trunc)
            agent.store(obs, act, rew, nxt, done)
            if step >= 128 and step % 4 == 0:
                st = agent.update()
                readiness_list.append(st["readiness"])
                rank_list.append(st["effective_rank"])
            ep_ret += float(rew)
            if done:
                ep_returns.append(ep_ret)
                ep_regimes.append(ep_reg)
                ep_ret = 0.0
                obs, info_r = env.reset()
                ep_reg = int(info_r.get("regime_id", 0))
            else:
                obs = nxt
    finally:
        env.close()

    nom_spec = MotorRegimeSpec(regime_id=98, mass_scale=1.0, friction_scale=1.0, fatigue_rate=0.008, motor_noise_std=0.03, signal_dep_noise=0.05)
    unseen_spec = MotorRegimeSpec(regime_id=99, mass_scale=2.5, friction_scale=1.8, fatigue_rate=0.020, motor_noise_std=0.06, signal_dep_noise=0.10)
    src_r = _eval_motor_zero_shot(agent, env_name, nom_spec, n_episodes=3, seed=seed + 5000, is_sac=True)
    zs_r = _eval_motor_zero_shot(agent, env_name, unseen_spec, n_episodes=3, seed=seed + 6000, is_sac=True)
    tg = compute_transfer_gap(src_r, zs_r)

    ep_arr = np.asarray(ep_returns if ep_returns else [ep_ret], dtype=np.float64)
    reg_arr = np.asarray(ep_regimes if ep_regimes else [ep_reg], dtype=np.int64)
    n_q = max(1, len(ep_arr) // 4)
    rec_events = compute_recovery_half_life(ep_arr, reg_arr)
    return {
        "suite": "motor",
        "env_name": env_name,
        "reward_delay": 0,
        "variant": "sac",
        "seed": seed,
        "params": agent.count_parameters(),
        "hidden_size": hidden_size,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "n_episodes": int(len(ep_arr)),
        "mean_return": float(np.mean(ep_arr)),
        "final_quarter_return": float(np.mean(ep_arr[-n_q:])),
        "mean_accuracy": None,
        "plasticity_score": compute_plasticity_score(ep_arr[:n_q], ep_arr[-n_q:]),
        "source_return": src_r,
        "zero_shot_return": zs_r,
        "transfer_gap": tg,
        "mean_recovery_eps": float(np.mean([e["recovery_episodes_90pct"] for e in rec_events])) if rec_events else 0.0,
        "failed_recovery_frac": float(np.mean([0.0 if e["recovered"] else 1.0 for e in rec_events])) if rec_events else 0.0,
        "mean_readiness": float(np.mean(readiness_list)) if readiness_list else 0.0,
        "final_readiness": float(np.mean(readiness_list[-max(1, len(readiness_list)//4):])) if readiness_list else 0.0,
        "mean_effective_rank": float(np.mean(rank_list)) if rank_list else 0.0,
        "final_effective_rank": float(np.mean(rank_list[-max(1, len(rank_list)//4):])) if rank_list else 0.0,
        "mean_dead_unit_frac": 0.0,
        "final_weight_l2_norm": 0.0,
        "mean_churn": 0.0,
        "total_turnovers": 0.0,
        "episode_returns_downsampled": [float(x) for x in ep_arr[:: max(1, len(ep_arr) // 30)]],
        "recovery_events": rec_events,
    }


def main() -> None:
    import torch

    from src.algorithms.dp_cet import compute_exact_bptt_delay_alignment
    from src.algorithms.dynaplastic_rl import AgentConfig, CompactSACAgent, DynaPlasticAgent
    from src.evaluation.rliable_eval import run_rliable_evaluation

    t_start = time.perf_counter()
    metrics_dir = ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    n_workers = 8
    seeds = list(range(10))

    # Shared compact network size for matched parameter budgets (~65k-80k params)
    base_hidden = 96
    obs_pad_cog, act_pad_cog = 6, 4
    target_cog_params = DynaPlasticAgent(obs_pad_cog, act_pad_cog, is_discrete=True, cfg=AgentConfig(variant="dynaplastic_full", hidden_size=base_hidden)).count_parameters()

    # 1. Fair validation hyperparameter sweep (equal grid across representative methods)
    print("=== [Phase 3.1] Validation Hyperparameter Sweep ===")
    lrs = [1e-4, 3e-4, 1e-3]
    churns = [0.0, 0.1]
    sweep_jobs = []
    for variant in ("dynaplastic_full", "ppo_gru", "c_chain"):
        for lr in lrs:
            for ch in churns:
                if variant == "ppo_gru" and ch > 0.0:
                    continue
                for sd in (100, 101):
                    sweep_jobs.append(
                        {
                            "suite": "cognitive",
                            "env_name": "PerceptualDecisionMaking-v0",
                            "variant": variant,
                            "seed": sd,
                            "lr": lr,
                            "churn_coef": ch,
                            "entropy_coef": 0.01,
                            "hidden_size": base_hidden,
                            "n_rollouts": 12,
                            "rollout_len": 64,
                            "ppo_epochs": 2,
                            "episodes_per_regime": 6,
                            "max_episode_steps": 48,
                            "obs_pad_dim": obs_pad_cog,
                            "act_pad_dim": act_pad_cog,
                            "target_params": target_cog_params,
                        }
                    )

    sweep_csv = metrics_dir / "hparam_sweep.csv"
    if sweep_csv.exists():
        print("  Reusing cached hparam_sweep.csv (idempotent resume).")
        with sweep_csv.open("r", encoding="utf-8") as fh:
            sweep_rows = [{k: (float(v) if k in ("lr", "churn_coef", "mean_return", "final_quarter_return", "elapsed_sec") else (int(v) if k == "seed" else v)) for k, v in row.items()} for row in csv.DictReader(fh)]
    else:
        sweep_rows = []
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            fut_map = {ex.submit(run_single_recurrent_job, j): j for j in sweep_jobs}
            for f in as_completed(fut_map):
                j = fut_map[f]
                r = f.result()
                sweep_rows.append(
                    {
                        "variant": j["variant"],
                        "lr": j["lr"],
                        "churn_coef": j["churn_coef"],
                        "seed": j["seed"],
                        "mean_return": r["mean_return"],
                        "final_quarter_return": r["final_quarter_return"],
                        "elapsed_sec": r["elapsed_sec"],
                    }
                )
        with sweep_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["variant", "lr", "churn_coef", "seed", "mean_return", "final_quarter_return", "elapsed_sec"])
            w.writeheader()
            w.writerows(sweep_rows)

    # Select shared best LR (highest average across all tuned variants to stay strictly fair!)
    lr_scores: dict[float, list[float]] = {lr: [] for lr in lrs}
    for row in sweep_rows:
        lr_scores[row["lr"]].append(row["final_quarter_return"])
    best_lr = max(lrs, key=lambda x: float(np.mean(lr_scores[x])))
    print(f"Selected shared best_lr={best_lr} (means={{ {', '.join(f'{k}:{np.mean(v):.3f}' for k,v in lr_scores.items())} }})")

    # 2. Suite A — 4 NeuroGym continual cognitive tasks x 10 seeds x 10 variants (incl. ablations & untrained null)
    print("=== [Phase 3.2] Suite A: 4 Non-Stationary Cognitive Tasks x 10 seeds ===")
    cog_variants = (
        "dynaplastic_full",
        "wo_dp_cet",
        "wo_or_hp",
        "wo_lr_ncg",
        "ppo_gru",
        "continual_backprop",
        "l2_init",
        "c_chain",
        "fixed_cet",
        "untrained_random_rnn",
    )
    cog_tasks = (
        "PerceptualDecisionMaking-v0",
        "DelayComparison-v0",
        "ContextDecisionMaking-v0",
        "GoNogo-v0",
    )
    cog_json = metrics_dir / "phase3_cognitive_runs.json"
    if cog_json.exists():
        cog_results = json.loads(cog_json.read_text(encoding="utf-8"))
        print(f"  Reusing cached {cog_json.name} ({len(cog_results)} runs)")
    else:
        cog_jobs = []
        for task in cog_tasks:
            for variant in cog_variants:
                for sd in seeds:
                    cog_jobs.append(
                        {
                            "suite": "cognitive",
                            "env_name": task,
                            "variant": variant,
                            "seed": sd,
                            "lr": best_lr,
                            "churn_coef": 0.1 if variant in ("dynaplastic_full", "wo_dp_cet", "wo_lr_ncg", "c_chain") else 0.0,
                            "entropy_coef": 0.01,
                            "hidden_size": base_hidden,
                            "n_rollouts": 20,
                            "rollout_len": 64,
                            "ppo_epochs": 2,
                            "episodes_per_regime": 6,
                            "max_episode_steps": 48,
                            "obs_pad_dim": obs_pad_cog,
                            "act_pad_dim": act_pad_cog,
                            "target_params": target_cog_params,
                            "save_ckpt": bool(task == "PerceptualDecisionMaking-v0" and sd in (0, 1, 2) and variant in ("dynaplastic_full", "ppo_gru", "continual_backprop", "c_chain", "fixed_cet", "wo_lr_ncg", "untrained_random_rnn")),
                            "log_raw": bool(sd == 0 and task == "PerceptualDecisionMaking-v0"),
                        }
                    )

        cog_results = []
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(run_single_recurrent_job, j) for j in cog_jobs]
            for i, f in enumerate(as_completed(futs), 1):
                cog_results.append(f.result())
                if i % 80 == 0 or i == len(futs):
                    print(f"  Cognitive progress: {i}/{len(futs)} ({time.perf_counter() - t_start:.1f}s)")
        cog_json.write_text(json.dumps(cog_results, indent=2), encoding="utf-8")

    # 3. Suite B — MuJoCo Reacher-v4 & HalfCheetah-v4 x 10 seeds x (recurrent variants + matched SAC)
    print("=== [Phase 3.3] Suite B: Non-Stationary MuJoCo Motor Control x 10 seeds ===")
    motor_tasks = ("Reacher-v4", "HalfCheetah-v4")
    mot_json = metrics_dir / "phase3_motor_runs.json"
    if mot_json.exists():
        motor_results = json.loads(mot_json.read_text(encoding="utf-8"))
        print(f"  Reusing cached {mot_json.name} ({len(motor_results)} runs)")
    else:
        motor_results = []
        motor_jobs = []
        sac_jobs = []
        import gymnasium as gym

        for env_id in motor_tasks:
            tmp_e = gym.make(env_id)
            obs_d = int(np.prod(tmp_e.observation_space.shape))
            act_d = int(np.prod(tmp_e.action_space.shape))
            tmp_e.close()
            tgt_p = DynaPlasticAgent(obs_d, act_d, is_discrete=False, cfg=AgentConfig(variant="dynaplastic_full", hidden_size=base_hidden)).count_parameters()
            best_sh, best_se = 64, float("inf")
            for sh in range(48, 160, 4):
                err = abs(CompactSACAgent(obs_d, act_d, hidden_size=sh).count_parameters() - tgt_p)
                if err < best_se:
                    best_se = err
                    best_sh = sh

            n_roll_m = 16
            roll_len_m = 80
            for variant in cog_variants:
                for sd in seeds:
                    motor_jobs.append(
                        {
                            "suite": "motor",
                            "env_name": env_id,
                            "variant": variant,
                            "seed": sd,
                            "lr": best_lr,
                            "churn_coef": 0.1 if variant in ("dynaplastic_full", "wo_dp_cet", "wo_lr_ncg", "c_chain") else 0.0,
                            "entropy_coef": 0.005,
                            "hidden_size": base_hidden,
                            "n_rollouts": n_roll_m,
                            "rollout_len": roll_len_m,
                            "ppo_epochs": 2,
                            "episodes_per_regime": 6 if env_id == "Reacher-v4" else 1,
                            "target_params": tgt_p,
                            "save_ckpt": bool(env_id == "Reacher-v4" and sd in (0, 1, 2) and variant in ("dynaplastic_full", "ppo_gru", "continual_backprop", "c_chain", "fixed_cet", "wo_lr_ncg", "untrained_random_rnn")),
                            "log_raw": bool(sd == 0 and env_id == "Reacher-v4"),
                        }
                    )
            for sd in seeds:
                sac_jobs.append(
                    {
                        "env_name": env_id,
                        "seed": sd,
                        "total_steps": n_roll_m * roll_len_m,
                        "sac_hidden": best_sh,
                        "lr": best_lr,
                        "episodes_per_regime": 8 if env_id == "Reacher-v4" else 1,
                    }
                )

        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(run_single_recurrent_job, j) for j in motor_jobs] + [ex.submit(run_single_sac_job, j) for j in sac_jobs]
            for i, f in enumerate(as_completed(futs), 1):
                motor_results.append(f.result())
                if i % 40 == 0 or i == len(futs):
                    print(f"  Motor progress: {i}/{len(futs)} ({time.perf_counter() - t_start:.1f}s)")
        mot_json.write_text(json.dumps(motor_results, indent=2), encoding="utf-8")

    # 4. Delayed-Credit-Assignment Stress Test: T in {10, 50, 100, 250}
    print("=== [Phase 3.4] Delayed-Credit-Assignment Curve T in {10, 50, 100, 250} ===")
    delays = [10, 50, 100, 250]
    bptt_json = metrics_dir / "phase3_delay_bptt.json"
    if bptt_json.exists():
        bptt_rows = json.loads(bptt_json.read_text(encoding="utf-8"))
    else:
        bptt_rows = []
        for d in delays:
            for sd in seeds:
                bptt_rows.append(compute_exact_bptt_delay_alignment(hidden_size=48, delay=d, seed=sd))
        bptt_json.write_text(json.dumps(bptt_rows, indent=2), encoding="utf-8")

    drl_json = metrics_dir / "phase3_delay_rl.json"
    if drl_json.exists():
        delay_rl_results = json.loads(drl_json.read_text(encoding="utf-8"))
    else:
        delay_jobs = []
        for d in delays:
            for variant in ("dynaplastic_full", "fixed_cet", "ppo_gru"):
                for sd in seeds:
                    delay_jobs.append(
                        {
                            "suite": "cognitive",
                            "env_name": "PerceptualDecisionMaking-v0",
                            "reward_delay": d,
                            "variant": variant,
                            "seed": sd,
                            "lr": best_lr,
                            "churn_coef": 0.1 if variant == "dynaplastic_full" else 0.0,
                            "entropy_coef": 0.01,
                            "hidden_size": base_hidden,
                            "n_rollouts": 16,
                            "rollout_len": 64,
                            "ppo_epochs": 2,
                            "episodes_per_regime": 8,
                            "max_episode_steps": max(48, min(120, d + 20)),
                            "obs_pad_dim": obs_pad_cog,
                            "act_pad_dim": act_pad_cog,
                            "target_params": target_cog_params,
                        }
                    )
        delay_rl_results = []
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(run_single_recurrent_job, j) for j in delay_jobs]
            for i, f in enumerate(as_completed(futs), 1):
                delay_rl_results.append(f.result())
                if i % 40 == 0 or i == len(futs):
                    print(f"  Delay RL progress: {i}/{len(futs)} ({time.perf_counter() - t_start:.1f}s)")
        drl_json.write_text(json.dumps(delay_rl_results, indent=2), encoding="utf-8")

    # 5. Aggregate rliable statistics (50,000 stratified bootstrap reps, 2,000 PoI)
    print("=== [Phase 3.5] Computing rliable Stratified Bootstrap Statistics ===")
    def _build_matrix(rows: list[dict[str, Any]], tasks: tuple[str, ...], variants: tuple[str, ...], metric_key: str) -> dict[str, np.ndarray]:
        out = {}
        for v in variants:
            mat = np.full((len(seeds), len(tasks)), np.nan, dtype=np.float64)
            for ti, tname in enumerate(tasks):
                sub = {r["seed"]: r[metric_key] for r in rows if r["variant"] == v and r["env_name"] == tname}
                for si, sd in enumerate(seeds):
                    if sd in sub and sub[sd] is not None:
                        mat[si, ti] = float(sub[sd])
            out[v] = mat
        return out

    cog_score_dict = _build_matrix(cog_results, cog_tasks, cog_variants, "final_quarter_return")
    rliable_cog = run_rliable_evaluation(cog_score_dict, bootstrap_reps=50000, poi_reps=2000, reference_algo="dynaplastic_full", seed=42)

    mot_variants = cog_variants + ("sac",)
    mot_score_dict = _build_matrix(motor_results, motor_tasks, mot_variants, "final_quarter_return")
    rliable_mot = run_rliable_evaluation(mot_score_dict, bootstrap_reps=50000, poi_reps=2000, reference_algo="dynaplastic_full", seed=43)

    # Combined 6-task suite across shared recurrent variants
    all_tasks = cog_tasks + motor_tasks
    # Standardize per-task z-scores first so Reacher/HalfCheetah/NeuroGym are commensurate
    def _build_task_minmax(rows: list[dict[str, Any]], tasks: tuple[str, ...], variants: tuple[str, ...], key: str) -> dict[str, np.ndarray]:
        raw = _build_matrix(rows, tasks, variants, key)
        normed = {v: np.zeros_like(raw[v]) for v in variants}
        for ti in range(len(tasks)):
            col_vals = np.concatenate([raw[v][:, ti] for v in variants])
            lo, hi = float(np.nanmin(col_vals)), float(np.nanmax(col_vals))
            span = max(hi - lo, 1e-8)
            for v in variants:
                normed[v][:, ti] = (raw[v][:, ti] - lo) / span
        return normed

    combined_dict = _build_task_minmax(cog_results + motor_results, all_tasks, cog_variants, "final_quarter_return")
    rliable_combined = run_rliable_evaluation(combined_dict, bootstrap_reps=50000, poi_reps=2000, reference_algo="dynaplastic_full", seed=44)

    # 6. Optimization Readiness vs. Effective Rank as predictors of regime-shift recovery failure
    all_runs = [r for r in cog_results + motor_results if r["variant"] != "untrained_random_rnn"]
    readiness_vals = np.array([r["mean_readiness"] for r in all_runs], dtype=np.float64)
    eff_rank_vals = np.array([r["mean_effective_rank"] for r in all_runs], dtype=np.float64)
    fail_vals = np.array([r["failed_recovery_frac"] for r in all_runs], dtype=np.float64)
    rec_eps_vals = np.array([r["mean_recovery_eps"] for r in all_runs], dtype=np.float64)

    r_or_fail, p_or_fail = stats.spearmanr(readiness_vals, fail_vals)
    r_er_fail, p_er_fail = stats.spearmanr(eff_rank_vals, fail_vals)
    r_or_rec, p_or_rec = stats.spearmanr(readiness_vals, rec_eps_vals)
    r_er_rec, p_er_rec = stats.spearmanr(eff_rank_vals, rec_eps_vals)

    # Save complete compact artifacts
    (metrics_dir / "phase3_cognitive_runs.json").write_text(json.dumps(cog_results, indent=2), encoding="utf-8")
    (metrics_dir / "phase3_motor_runs.json").write_text(json.dumps(motor_results, indent=2), encoding="utf-8")
    (metrics_dir / "phase3_delay_bptt.json").write_text(json.dumps(bptt_rows, indent=2), encoding="utf-8")
    (metrics_dir / "phase3_delay_rl.json").write_text(json.dumps(delay_rl_results, indent=2), encoding="utf-8")

    summary = {
        "best_shared_lr": best_lr,
        "total_wall_clock_sec": round(time.perf_counter() - t_start, 2),
        "n_seeds": len(seeds),
        "cog_tasks": list(cog_tasks),
        "motor_tasks": list(motor_tasks),
        "rliable_cognitive": rliable_cog,
        "rliable_motor": rliable_mot,
        "rliable_combined_6tasks": rliable_combined,
        "plasticity_diagnostic_correlations": {
            "n_runs": int(len(all_runs)),
            "readiness_vs_failed_recovery_spearman": float(r_or_fail) if np.isfinite(r_or_fail) else 0.0,
            "readiness_vs_failed_recovery_p": float(p_or_fail) if np.isfinite(p_or_fail) else 1.0,
            "eff_rank_vs_failed_recovery_spearman": float(r_er_fail) if np.isfinite(r_er_fail) else 0.0,
            "eff_rank_vs_failed_recovery_p": float(p_er_fail) if np.isfinite(p_er_fail) else 1.0,
            "readiness_vs_recovery_eps_spearman": float(r_or_rec) if np.isfinite(r_or_rec) else 0.0,
            "readiness_vs_recovery_eps_p": float(p_or_rec) if np.isfinite(p_or_rec) else 1.0,
            "eff_rank_vs_recovery_eps_spearman": float(r_er_rec) if np.isfinite(r_er_rec) else 0.0,
            "eff_rank_vs_recovery_eps_p": float(p_er_rec) if np.isfinite(p_er_rec) else 1.0,
        },
        "transfer_gap_motor_summary": {
            v: {
                "mean_plasticity_score": float(np.mean([r["plasticity_score"] for r in motor_results if r["variant"] == v])),
                "mean_transfer_gap": float(np.mean([r["transfer_gap"] for r in motor_results if r["variant"] == v and r["transfer_gap"] is not None])),
                "std_transfer_gap": float(np.std([r["transfer_gap"] for r in motor_results if r["variant"] == v and r["transfer_gap"] is not None])),
            }
            for v in mot_variants
        },
    }
    (metrics_dir / "phase3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== Phase 3 COMPLETE in {summary['total_wall_clock_sec']:.1f}s ===")


if __name__ == "__main__":
    main()
