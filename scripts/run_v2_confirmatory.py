"""DynaPlastic-RL v2 Pre-Registered Confirmatory Suite (612 new executed seed runs).

Matches v1 seeds, task parameters, and ~60k parameter budgets identically for
apple-to-apple comparison:
  - V2.1: 6-task continual RL (4 cognitive + 2 motor) x 6 v2/new variants x 10 seeds (360 runs)
  - V2.2: Deep-horizon reversal rescue (48-rollout PDM/ContextDM, 40-rollout Reacher-v4)
          x 6 v2/new variants x 6 seeds (108 runs)
  - V2.3: Cross-task delay-credit replication on DelayComparison-v0 (T in {10,50,100,250})
          x 6 configs (n=1,2,3,4 + dynaplastic_v2 + multibank) x 6 seeds (144 runs)
  - V2.4: Combined v1+v2 rliable 50k stratified bootstrap + zero-shot retention ratio.
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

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


def _run_v2_job(job: dict[str, Any]) -> dict[str, Any]:
    _worker_init()
    import torch

    from src.algorithms.dynaplastic_rl import AgentConfig, DynaPlasticAgent
    from src.envs.cognitive_suite import NonStationaryNeuroGymEnv
    from src.envs.motor_suite import (
        MotorRegimeSpec,
        NonStationaryMotorWrapper,
        compute_plasticity_score,
        compute_transfer_gap,
    )
    from src.evaluation.rliable_eval import compute_recovery_half_life
    from src.utils.seeding import set_global_seed

    suite = job["suite"]
    env_name = job["env_name"]
    variant = job["variant"]
    label = job.get("label", variant)
    seed = int(job["seed"])
    lr = float(job["lr"])
    churn_coef = float(job["churn_coef"])
    entropy_coef = float(job["entropy_coef"])
    n_rollouts = int(job["n_rollouts"])
    rollout_len = int(job["rollout_len"])
    ppo_epochs = int(job["ppo_epochs"])
    cascade_order = int(job.get("cascade_order", 2))
    reward_delay = int(job.get("reward_delay", 0))
    target_params = int(job["target_params"])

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
        churn_coef=churn_coef,
        shift_churn_kappa=float(job.get("shift_churn_kappa", 2.5)),
        shift_churn_theta=float(job.get("shift_churn_theta", 0.6)),
        entropy_coef=entropy_coef,
        rollout_len=rollout_len,
        ppo_epochs=ppo_epochs,
        cascade_order=cascade_order,
        seed=seed,
    )
    agent = DynaPlasticAgent(obs_dim, act_dim, is_discrete=is_discrete, cfg=cfg, match_target_params=target_params)

    obs, info = env.reset(seed=seed)
    h, ctx = agent.model.init_state(1)
    c_cell = torch.zeros_like(h)
    if agent.cet_bank is not None:
        agent.cet_bank.reset_state(num_envs=1)

    ep_returns, ep_regimes = [], []
    traj_ret, traj_erank, traj_dead, traj_eff_churn = [], [], [], []
    ep_ret = 0.0
    ep_regime = int(info.get("regime_id", 0))
    record_traj = bool(job.get("record_traj", False))

    try:
        for _ in range(n_rollouts):
            obs_b, act_b, lp_b, rew_b, don_b, val_b = [], [], [], [], [], []
            alpha_b, sal_b, surp_b = [], [], []
            init_h = h.detach().clone()
            init_ctx = ctx.detach().clone()
            r_sum = 0.0

            for _ in range(rollout_len):
                act_np, out = agent.act(obs, h, ctx, deterministic=False, lstm_c=c_cell)
                act_step = int(act_np[0]) if is_discrete else act_np[0]
                nxt_obs, rew, term, trunc, info = env.step(act_step)
                done = bool(term or trunc)
                ep_ret += float(rew)
                r_sum += float(rew)

                obs_b.append(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
                act_b.append(torch.as_tensor(act_np, dtype=torch.long if is_discrete else torch.float32))
                lp_b.append(out["log_prob"].detach())
                rew_b.append(torch.tensor([float(rew)], dtype=torch.float32))
                don_b.append(torch.tensor([float(done)], dtype=torch.float32))
                val_b.append(out["value"].detach())

                td_est = torch.tensor([float(rew)], dtype=torch.float32) - out["value"].detach()
                if agent.flags["use_distributional"]:
                    surp = agent.model.value_head.rpe_surprise(out["quantiles"], td_est)
                    unc = out["quantiles"].detach().std(dim=-1)
                else:
                    surp = td_est.abs().clamp(0.0, 10.0)
                    unc = td_est.abs()
                surp_b.append(surp.detach())

                if agent.cet_bank is not None:
                    alpha_t, sal_t = agent.cet_bank.modulate(surp)
                    alpha_b.append(alpha_t.detach())
                    sal_b.append(sal_t.detach())
                else:
                    alpha_b.append(torch.tensor([agent.cfg.cascade_alpha_base], dtype=torch.float32))
                    sal_b.append(torch.tensor([0.5], dtype=torch.float32))

                done_t = torch.tensor([float(done)], dtype=torch.float32)
                h = out["h_next"].detach() * (1.0 - done_t.view(-1, 1))
                c_cell = out["c_next"].detach() * (1.0 - done_t.view(-1, 1))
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
                _, n_out = agent.act(obs, h, ctx, deterministic=False, lstm_c=c_cell)
                next_val = n_out["value"].detach()

            rollout = {
                "obs": torch.stack(obs_b, dim=0),
                "actions": torch.stack(act_b, dim=0),
                "log_probs": torch.stack(lp_b, dim=0),
                "rewards": torch.stack(rew_b, dim=0),
                "dones": torch.stack(don_b, dim=0),
                "values": torch.stack(val_b, dim=0),
                "next_value": next_val,
                "init_h": init_h,
                "init_ctx": init_ctx,
                "alpha_seq": torch.stack(alpha_b, dim=0),
                "salience_seq": torch.stack(sal_b, dim=0),
                "surprise_seq": torch.stack(surp_b, dim=0),
            }
            stats = agent.update_from_rollout(rollout)
            if record_traj:
                traj_ret.append(round(r_sum, 4))
                traj_erank.append(round(stats["effective_rank"], 4))
                traj_dead.append(round(stats["dead_unit_frac"], 5))
                traj_eff_churn.append(round(stats["eff_churn_coef"], 5))

        # Match v1 exact episode accounting: only full completed episodes unless none completed
        ep_arr = np.asarray(ep_returns if ep_returns else [ep_ret], dtype=np.float64)
        reg_arr = np.asarray(ep_regimes if ep_returns else [ep_regime], dtype=np.int64)

        # Optional greedy fixation audit on PDM deep rescue
        greedy_non_fix = None
        if job.get("eval_greedy", False):
            non_fix, tot = 0, 0
            obs_g, _ = env.reset(seed=seed + 5001)
            hg, ctxg = agent.model.init_state(1)
            cg = torch.zeros_like(hg)
            for _ in range(96):
                a_g, o_g = agent.act(obs_g, hg, ctxg, deterministic=True, lstm_c=cg)
                tot += 1
                if int(a_g[0]) != 0:
                    non_fix += 1
                obs_g, _, t_g, tr_g, _ = env.step(int(a_g[0]))
                hg = o_g["h_next"].detach() * (0.0 if (t_g or tr_g) else 1.0)
                cg = o_g["c_next"].detach() * (0.0 if (t_g or tr_g) else 1.0)
                if t_g or tr_g:
                    obs_g, _ = env.reset()
            greedy_non_fix = float(non_fix / max(1, tot))

        # Optional zero-shot 2.5x mass transfer evaluation on motor suite
        src_ret, zs_ret, tgap, ret_ratio = None, None, None, None
        if suite == "motor" and job.get("eval_transfer", False):
            src_spec = MotorRegimeSpec(regime_id=1, mass_scale=1.0, friction_scale=1.0, fatigue_rate=0.008, motor_noise_std=0.03, signal_dep_noise=0.05)
            tgt_spec = MotorRegimeSpec(regime_id=9, mass_scale=2.5, friction_scale=1.8, fatigue_rate=0.020, motor_noise_std=0.06, signal_dep_noise=0.10)

            def _eval_spec(spec: Any, n_ep: int) -> float:
                e_ev = NonStationaryMotorWrapper(env_id=env_name, fixed_regime=spec, seed=seed + 900)
                rs = []
                try:
                    for ep in range(n_ep):
                        oe, _ = e_ev.reset(seed=seed + 900 + ep * 13)
                        he, ctxe = agent.model.init_state(1)
                        ce = torch.zeros_like(he)
                        er = 0.0
                        for _ in range(1000):
                            ae, oe_out = agent.act(oe, he, ctxe, deterministic=True, lstm_c=ce)
                            oe, re_v, te, tre, _ = e_ev.step(ae[0])
                            he = oe_out["h_next"].detach()
                            ce = oe_out["c_next"].detach()
                            td_e = torch.tensor([float(re_v)]) - oe_out["value"].detach()
                            un_e = oe_out["quantiles"].detach().std(dim=-1) if agent.flags["use_distributional"] else td_e.abs()
                            ctxe = agent.model.update_tonic_context(ctxe.detach(), td_e, torch.tensor([float(re_v)]), un_e)
                            er += float(re_v)
                            if te or tre:
                                break
                        rs.append(er)
                finally:
                    e_ev.close()
                return float(np.mean(rs))

            src_ret = _eval_spec(src_spec, 3)
            zs_ret = _eval_spec(tgt_spec, 3)
            tgap = compute_transfer_gap(src_ret, zs_ret)
            # Retention ratio: for negative costs, ratio |src| / |zs| (1.0 = no loss, <1 = worse)
            if src_ret < 0 and zs_ret < 0:
                ret_ratio = float(abs(src_ret) / max(abs(zs_ret), 1e-6))
            elif src_ret > 0:
                ret_ratio = float(zs_ret / max(src_ret, 1e-6))
            else:
                ret_ratio = 1.0
    finally:
        env.close()

    q = max(1, len(ep_arr) // 4)
    final_q = float(np.mean(ep_arr[-q:]))
    plast = compute_plasticity_score(ep_arr[:q], ep_arr[-q:])
    rec_events = compute_recovery_half_life(ep_arr, reg_arr, target_fraction=0.90)
    mean_rec = float(np.mean([e["recovery_episodes_90pct"] for e in rec_events])) if rec_events else 0.0

    return {
        "suite": suite,
        "env_name": env_name,
        "variant": variant,
        "label": label,
        "reward_delay": reward_delay,
        "cascade_order": cascade_order,
        "seed": seed,
        "params": agent.count_parameters(),
        "hidden_size": agent.hidden_size,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "mean_return": float(np.mean(ep_arr)),
        "final_quarter_return": final_q,
        "plasticity_score": plast,
        "mean_recovery_eps": mean_rec,
        "final_effective_rank": stats["effective_rank"],
        "final_dead_unit_frac": stats["dead_unit_frac"],
        "final_eff_churn_coef": stats["eff_churn_coef"],
        "greedy_non_fix_frac": greedy_non_fix,
        "source_return": src_ret,
        "zero_shot_return": zs_ret,
        "transfer_gap": tgap,
        "transfer_retention_ratio": ret_ratio,
        "traj_return": traj_ret if record_traj else None,
        "traj_eff_rank": traj_erank if record_traj else None,
        "traj_dead_unit": traj_dead if record_traj else None,
        "traj_eff_churn_coef": traj_eff_churn if record_traj else None,
    }


def main() -> None:
    t_all = time.perf_counter()
    metrics_dir = ROOT / "results" / "metrics"
    n_workers = min(8, os.cpu_count() or 4)
    from src.algorithms.dynaplastic_rl import AgentConfig, DynaPlasticAgent
    from src.evaluation.rliable_eval import run_rliable_evaluation
    import gymnasium as gym

    cog_tasks = ("PerceptualDecisionMaking-v0", "DelayComparison-v0", "ContextDecisionMaking-v0", "GoNogo-v0")
    mot_tasks = ("Reacher-v4", "HalfCheetah-v4")
    v2_specs = [
        ("dynaplastic_v2", 2, 0.05),
        ("dynaplastic_v2_noshift", 2, 0.10),
        ("dynaplastic_v2_multibank", 3, 0.05),
        ("ppo_gamma2", 2, 0.0),
        ("c_chain_tuned", 3, 0.01),
        ("ppo_lstm", 3, 0.0),
    ]
    target_cog = DynaPlasticAgent(6, 4, is_discrete=True, cfg=AgentConfig(variant="dynaplastic_full", hidden_size=96)).count_parameters()
    target_mot_map: dict[str, int] = {}
    for mt in mot_tasks:
        te = gym.make(mt)
        od, ad = int(np.prod(te.observation_space.shape)), int(np.prod(te.action_space.shape))
        te.close()
        target_mot_map[mt] = DynaPlasticAgent(od, ad, is_discrete=False, cfg=AgentConfig(variant="dynaplastic_full", hidden_size=96)).count_parameters()

    # ------------------------------------------------------------------
    # V2.1: Exact same-seed 6-task continual RL suite (360 runs)
    # ------------------------------------------------------------------
    v2_6_path = metrics_dir / "v2_6task_runs.json"
    if v2_6_path.exists():
        v2_6_rows = json.loads(v2_6_path.read_text(encoding="utf-8"))
        print(f"Reusing cached {v2_6_path.name} ({len(v2_6_rows)} runs)")
    else:
        jobs = []
        for task in cog_tasks:
            for var, ord_n, c_coef in v2_specs:
                for sd in range(10):
                    jobs.append(
                        {
                            "suite": "cognitive",
                            "env_name": task,
                            "variant": var,
                            "label": var,
                            "seed": sd,
                            "lr": 3e-4,
                            "churn_coef": c_coef,
                            "entropy_coef": 0.01,
                            "n_rollouts": 20,
                            "rollout_len": 64,
                            "ppo_epochs": 2,
                            "episodes_per_regime": 6,
                            "max_episode_steps": 48,
                            "cascade_order": ord_n,
                            "target_params": target_cog,
                        }
                    )
        for task in mot_tasks:
            for var, ord_n, c_coef in v2_specs:
                for sd in range(10):
                    jobs.append(
                        {
                            "suite": "motor",
                            "env_name": task,
                            "variant": var,
                            "label": var,
                            "seed": sd,
                            "lr": 3e-4,
                            "churn_coef": c_coef,
                            "entropy_coef": 0.005,
                            "n_rollouts": 16,
                            "rollout_len": 80,
                            "ppo_epochs": 2,
                            "episodes_per_regime": 6 if task == "Reacher-v4" else 1,
                            "cascade_order": ord_n,
                            "target_params": target_mot_map[task],
                            "eval_transfer": True,
                        }
                    )
        print(f"=== [V2.1] Running {len(jobs)} same-seed 6-task continual RL jobs ({n_workers} workers) ===")
        v2_6_rows = []
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_run_v2_job, j) for j in jobs]
            for i, f in enumerate(as_completed(futs), 1):
                v2_6_rows.append(f.result())
                if i % 60 == 0 or i == len(futs):
                    print(f"  V2.1 progress: {i}/{len(futs)} ({time.perf_counter() - t_all:.1f}s)")
        v2_6_path.write_text(json.dumps(v2_6_rows, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # V2.2: Deep-horizon reversal rescue (108 runs, exact same seeds 0..5)
    # ------------------------------------------------------------------
    v2_deep_path = metrics_dir / "v2_deep_rescue_runs.json"
    if v2_deep_path.exists():
        v2_deep_rows = json.loads(v2_deep_path.read_text(encoding="utf-8"))
        print(f"Reusing cached {v2_deep_path.name} ({len(v2_deep_rows)} runs)")
    else:
        djobs = []
        for task in ("PerceptualDecisionMaking-v0", "ContextDecisionMaking-v0"):
            for var, ord_n, c_coef in v2_specs:
                for sd in range(6):
                    djobs.append(
                        {
                            "suite": "cognitive",
                            "env_name": task,
                            "variant": var,
                            "label": var,
                            "seed": sd,
                            "lr": 3e-4,
                            "churn_coef": c_coef,
                            "entropy_coef": 0.04,
                            "n_rollouts": 48,
                            "rollout_len": 64,
                            "ppo_epochs": 3,
                            "episodes_per_regime": 10,
                            "max_episode_steps": 48,
                            "cascade_order": ord_n,
                            "target_params": target_cog,
                            "eval_greedy": (task == "PerceptualDecisionMaking-v0"),
                            "record_traj": True,
                        }
                    )
        for var, ord_n, c_coef in v2_specs:
            for sd in range(6):
                djobs.append(
                    {
                        "suite": "motor",
                        "env_name": "Reacher-v4",
                        "variant": var,
                        "label": var,
                        "seed": sd,
                        "lr": 3e-4,
                        "churn_coef": c_coef,
                        "entropy_coef": 0.01,
                        "n_rollouts": 40,
                        "rollout_len": 80,
                        "ppo_epochs": 3,
                        "episodes_per_regime": 10,
                        "cascade_order": ord_n,
                        "target_params": target_mot_map["Reacher-v4"],
                        "record_traj": True,
                    }
                )
        print(f"=== [V2.2] Running {len(djobs)} deep-horizon rescue jobs ({n_workers} workers) ===")
        v2_deep_rows = []
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_run_v2_job, j) for j in djobs]
            for i, f in enumerate(as_completed(futs), 1):
                v2_deep_rows.append(f.result())
                if i % 36 == 0 or i == len(futs):
                    print(f"  V2.2 progress: {i}/{len(futs)} ({time.perf_counter() - t_all:.1f}s)")
        v2_deep_path.write_text(json.dumps(v2_deep_rows, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # V2.3: Cross-task delay-credit replication on DelayComparison-v0 (144 runs)
    # ------------------------------------------------------------------
    v2_del_path = metrics_dir / "v2_delay_replication.json"
    if v2_del_path.exists():
        v2_del_rows = json.loads(v2_del_path.read_text(encoding="utf-8"))
        print(f"Reusing cached {v2_del_path.name} ({len(v2_del_rows)} runs)")
    else:
        del_configs = [
            ("dynaplastic_full", "v1_order1", 1, 0.10),
            ("dynaplastic_full", "v1_order2", 2, 0.10),
            ("dynaplastic_full", "v1_order3", 3, 0.10),
            ("dynaplastic_full", "v1_order4", 4, 0.10),
            ("dynaplastic_v2", "dynaplastic_v2", 2, 0.05),
            ("dynaplastic_v2_multibank", "dynaplastic_v2_multibank", 3, 0.05),
        ]
        rjobs = []
        for delay in (10, 50, 100, 250):
            for var, lbl, ord_n, c_coef in del_configs:
                for sd in range(6):
                    rjobs.append(
                        {
                            "suite": "cognitive",
                            "env_name": "DelayComparison-v0",
                            "variant": var,
                            "label": lbl,
                            "reward_delay": delay,
                            "seed": sd,
                            "lr": 3e-4,
                            "churn_coef": c_coef,
                            "entropy_coef": 0.01,
                            "n_rollouts": 16,
                            "rollout_len": 64,
                            "ppo_epochs": 2,
                            "episodes_per_regime": 8,
                            "max_episode_steps": max(48, min(120, delay + 20)),
                            "cascade_order": ord_n,
                            "target_params": target_cog,
                        }
                    )
        print(f"=== [V2.3] Running {len(rjobs)} DelayComparison-v0 replication jobs ({n_workers} workers) ===")
        v2_del_rows = []
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_run_v2_job, j) for j in rjobs]
            for i, f in enumerate(as_completed(futs), 1):
                v2_del_rows.append(f.result())
                if i % 36 == 0 or i == len(futs):
                    print(f"  V2.3 progress: {i}/{len(futs)} ({time.perf_counter() - t_all:.1f}s)")
        v2_del_path.write_text(json.dumps(v2_del_rows, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # V2.4: Combined v1 + v2 rliable 50,000-rep evaluation & summary
    # ------------------------------------------------------------------
    print("=== [V2.4] Aggregating Combined v1 + v2 rliable Statistics ===")
    v1_cog = json.loads((metrics_dir / "phase3_cognitive_runs.json").read_text(encoding="utf-8"))
    v1_mot = json.loads((metrics_dir / "phase3_motor_runs.json").read_text(encoding="utf-8"))
    v1_deep = json.loads((metrics_dir / "deep_continual_study.json").read_text(encoding="utf-8"))

    all_6_rows = v1_cog + v1_mot + v2_6_rows
    keep_algos = (
        "dynaplastic_v2",
        "dynaplastic_v2_noshift",
        "dynaplastic_v2_multibank",
        "ppo_gamma2",
        "c_chain_tuned",
        "ppo_lstm",
        "dynaplastic_full",
        "fixed_cet",
        "untrained_random_rnn",
        "ppo_gru",
        "c_chain",
        "continual_backprop",
        "l2_init",
    )
    all_tasks = cog_tasks + mot_tasks

    def _mat(rows: list[dict[str, Any]], tasks: tuple[str, ...]) -> dict[str, np.ndarray]:
        # Per-task min-max normalization to [0, 1] before pooling (standard rliable convention)
        # so high-magnitude motor tasks (HalfCheetah-v4) cannot compress cognitive tasks.
        out = {a: np.full((10, len(tasks)), np.nan, dtype=np.float64) for a in keep_algos}
        for ti, tk in enumerate(tasks):
            vals_tk = [float(r["final_quarter_return"]) for r in rows if r["variant"] in keep_algos and r["env_name"] == tk]
            lo, hi = (min(vals_tk), max(vals_tk)) if vals_tk else (0.0, 1.0)
            span = max(hi - lo, 1e-8)
            for a in keep_algos:
                sub = {int(r["seed"]): float(r["final_quarter_return"]) for r in rows if r["variant"] == a and r["env_name"] == tk}
                for sd in range(10):
                    if sd in sub:
                        out[a][sd, ti] = (sub[sd] - lo) / span
        return out

    rl_6_v2 = run_rliable_evaluation(_mat(all_6_rows, all_tasks), bootstrap_reps=50000, poi_reps=2000, reference_algo="dynaplastic_v2", seed=2026)
    rl_cog_v2 = run_rliable_evaluation(_mat(v1_cog + [r for r in v2_6_rows if r["suite"] == "cognitive"], cog_tasks), bootstrap_reps=50000, poi_reps=2000, reference_algo="dynaplastic_v2", seed=2027)
    rl_mot_v2 = run_rliable_evaluation(_mat(v1_mot + [r for r in v2_6_rows if r["suite"] == "motor"], mot_tasks), bootstrap_reps=50000, poi_reps=2000, reference_algo="dynaplastic_v2", seed=2028)

    # Zero-shot transfer gap & retention ratio summary (v1 + v2 motor)
    transfer_summary: dict[str, dict[str, float]] = {}
    for a in keep_algos:
        sub = [r for r in (v1_mot + v2_6_rows) if r.get("suite") == "motor" and r["variant"] == a and r.get("transfer_gap") is not None]
        if not sub:
            continue
        gaps = [float(r["transfer_gap"]) for r in sub]
        rats = []
        for r in sub:
            if r.get("transfer_retention_ratio") is not None:
                rats.append(float(r["transfer_retention_ratio"]))
            elif r.get("source_return") is not None and r.get("zero_shot_return") is not None and float(r["source_return"]) < 0 and float(r["zero_shot_return"]) < 0:
                rats.append(float(abs(r["source_return"]) / max(abs(r["zero_shot_return"]), 1e-6)))
        transfer_summary[a] = {
            "n_runs": len(sub),
            "mean_transfer_gap": float(np.mean(gaps)),
            "std_transfer_gap": float(np.std(gaps)),
            "mean_retention_ratio": float(np.mean(rats)) if rats else 0.0,
            "std_retention_ratio": float(np.std(rats)) if rats else 0.0,
        }

    # Deep rescue summary (v1 + v2 side by side)
    all_deep = v1_deep + v2_deep_rows
    deep_summary: dict[str, dict[str, Any]] = {}
    for tk in ("PerceptualDecisionMaking-v0", "ContextDecisionMaking-v0", "Reacher-v4"):
        deep_summary[tk] = {}
        vars_tk = sorted(set(r["variant"] for r in all_deep if r["env_name"] == tk))
        for v in vars_tk:
            sub = [r for r in all_deep if r["env_name"] == tk and r["variant"] == v]
            fq = [float(r["final_quarter_return"]) for r in sub]
            er = [float(r.get("final_effective_rank", r["traj_eff_rank"][-1] if r.get("traj_eff_rank") else 0.0)) for r in sub]
            dd = [float(r.get("final_dead_unit_frac", r["traj_dead_unit"][-1] if r.get("traj_dead_unit") else 0.0)) for r in sub]
            nff = [float(r["greedy_non_fix_frac"]) for r in sub if r.get("greedy_non_fix_frac") is not None]
            ec = [float(r["final_eff_churn_coef"]) for r in sub if r.get("final_eff_churn_coef") is not None]
            deep_summary[tk][v] = {
                "n_seeds": len(sub),
                "mean_final_q_return": float(np.mean(fq)),
                "std_final_q_return": float(np.std(fq)),
                "mean_final_eff_rank": float(np.mean(er)),
                "mean_final_dead_unit_frac": float(np.mean(dd)),
                "mean_greedy_non_fix_frac": float(np.mean(nff)) if nff else None,
                "mean_final_eff_churn_coef": float(np.mean(ec)) if ec else None,
            }

    # Cross-task delay replication summary (DelayComparison-v0)
    del_summary: dict[str, dict[str, dict[str, float]]] = {}
    for lbl in sorted(set(r["label"] for r in v2_del_rows)):
        del_summary[lbl] = {}
        for d in (10, 50, 100, 250):
            sub = [float(r["final_quarter_return"]) for r in v2_del_rows if r["label"] == lbl and int(r["reward_delay"]) == d]
            del_summary[lbl][str(d)] = {"mean": float(np.mean(sub)), "std": float(np.std(sub)), "n": len(sub)}

    summary = {
        "protocol_id": "dynaplastic_rl_v2_confirmatory_2026_12_20",
        "total_wall_clock_sec": round(time.perf_counter() - t_all, 2),
        "new_runs_executed": len(v2_6_rows) + len(v2_deep_rows) + len(v2_del_rows),
        "rliable_combined_6tasks_v2": rl_6_v2,
        "rliable_cognitive_v2": rl_cog_v2,
        "rliable_motor_v2": rl_mot_v2,
        "transfer_summary_v2": transfer_summary,
        "deep_rescue_summary": deep_summary,
        "delay_comparison_replication": del_summary,
    }
    (metrics_dir / "v2_confirmatory_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== V2 CONFIRMATORY QUICK READOUT ===")
    print("6-task IQM (top 8):")
    for k, v in sorted(rl_6_v2["summary_by_algo"].items(), key=lambda kv: kv[1]["iqm"], reverse=True)[:8]:
        print(f"  {k:26s}: {v['iqm']:.4f} [{v['iqm_ci'][0]:.4f}, {v['iqm_ci'][1]:.4f}]")
    print("Deep 48-rollout PDM rescue:")
    for k, v in sorted(deep_summary["PerceptualDecisionMaking-v0"].items(), key=lambda kv: kv[1]["mean_final_q_return"], reverse=True):
        print(f"  {k:26s}: ret={v['mean_final_q_return']:.4f}±{v['std_final_q_return']:.4f} rank={v['mean_final_eff_rank']:.2f} dead={v['mean_final_dead_unit_frac']:.4f} nff={v['mean_greedy_non_fix_frac']}")
    print("DelayComparison-v0 T=250 replication:")
    for lbl, dmap in del_summary.items():
        print(f"  {lbl:26s}: T=10:{dmap['10']['mean']:.3f} T=50:{dmap['50']['mean']:.3f} T=100:{dmap['100']['mean']:.3f} T=250:{dmap['250']['mean']:.3f}")
    print(f"Done in {summary['total_wall_clock_sec']:.1f}s -> v2_confirmatory_summary.json")


if __name__ == "__main__":
    main()
