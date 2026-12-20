"""Phase 2 parameter-matching table and 2-seed CPU smoke test."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.algorithms.dynaplastic_rl import AgentConfig, CompactSACAgent, DynaPlasticAgent, VARIANT_NAMES
from src.envs.cognitive_suite import NonStationaryNeuroGymEnv
from src.envs.motor_suite import NonStationaryMotorWrapper
from src.utils.seeding import JSONLExperimentLogger, configure_worker_threads, set_global_seed


def collect_and_update(agent: DynaPlasticAgent, env, n_rollouts: int, rollout_len: int, seed: int, logger: JSONLExperimentLogger) -> dict[str, object]:
    set_global_seed(seed)
    obs, info = env.reset(seed=seed)
    h, ctx = agent.model.init_state(1)
    if agent.cet_bank is not None:
        agent.cet_bank.reset_state(num_envs=1)

    ep_returns = []
    ep_ret = 0.0
    losses = []
    t0 = time.perf_counter()

    for r_idx in range(n_rollouts):
        obs_b, act_b, lp_b, rew_b, don_b, val_b = [], [], [], [], [], []
        alpha_b, sal_b = [], []
        init_h = h.detach().clone()
        init_ctx = ctx.detach().clone()

        for _ in range(rollout_len):
            action_np, out = agent.act(obs, h, ctx, deterministic=False)
            act_step = int(action_np[0]) if agent.is_discrete else action_np[0]
            nxt_obs, rew, term, trunc, info = env.step(act_step)
            done = bool(term or trunc)
            ep_ret += float(rew)

            obs_b.append(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
            act_b.append(torch.as_tensor(action_np, dtype=torch.float32 if not agent.is_discrete else torch.long))
            lp_b.append(out["log_prob"].detach())
            rew_b.append(torch.tensor([float(rew)], dtype=torch.float32))
            don_b.append(torch.tensor([float(done)], dtype=torch.float32))
            val_b.append(out["value"].detach())

            # Local DP-CET modulation signal from distributional quantile critic surprise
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
                ep_ret = 0.0
                obs, _ = env.reset()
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
        stats = agent.update_from_rollout(rollout)
        assert all(np.isfinite(v) for v in stats.values()), f"Non-finite stats: {stats}"
        losses.append(stats["loss"])
        logger.log_event({"event": "rollout_update", "rollout_idx": r_idx, **stats})

    dt = time.perf_counter() - t0
    return {
        "seed": seed,
        "elapsed_sec": round(dt, 3),
        "n_rollouts": n_rollouts,
        "n_episodes_completed": len(ep_returns),
        "mean_return": float(np.mean(ep_returns)) if ep_returns else ep_ret,
        "first_loss": float(losses[0]),
        "last_loss": float(losses[-1]),
        "finite_ok": True,
    }


def main() -> None:
    configure_worker_threads(4)
    # 1. Exact parameter count matching table
    obs_cog, act_cog = 3, 3
    ref_cog = DynaPlasticAgent(obs_cog, act_cog, is_discrete=True, cfg=AgentConfig(variant="dynaplastic_full", hidden_size=96))
    target_cog = ref_cog.count_parameters()
    param_table_cog = []
    for v in VARIANT_NAMES:
        ag = DynaPlasticAgent(obs_cog, act_cog, is_discrete=True, cfg=AgentConfig(variant=v, hidden_size=96), match_target_params=target_cog)
        n_p = ag.count_parameters()
        param_table_cog.append({
            "variant": v,
            "hidden_size": ag.hidden_size,
            "params": n_p,
            "rel_diff_pct": round(100.0 * (n_p - target_cog) / target_cog, 3),
        })

    # Motor suite param matching (including SAC)
    obs_mot, act_mot = 10, 2
    ref_mot = DynaPlasticAgent(obs_mot, act_mot, is_discrete=False, cfg=AgentConfig(variant="dynaplastic_full", hidden_size=96))
    target_mot = ref_mot.count_parameters()
    sac_best_h, sac_best_err = 64, float("inf")
    for h_s in range(48, 160, 4):
        s_ag = CompactSACAgent(obs_mot, act_mot, hidden_size=h_s)
        err = abs(s_ag.count_parameters() - target_mot)
        if err < sac_best_err:
            sac_best_err = err
            sac_best_h = h_s
    sac_params = CompactSACAgent(obs_mot, act_mot, hidden_size=sac_best_h).count_parameters()

    # 2. Two-seed CPU smoke tests on cognitive (NeuroGym) & motor (MuJoCo Reacher-v5)
    cog_results = []
    mot_results = []
    for seed in (0, 1):
        env_c = NonStationaryNeuroGymEnv("PerceptualDecisionMaking-v0", episodes_per_regime=5, max_episode_steps=60, seed=seed)
        ag_c = DynaPlasticAgent(env_c.obs_dim, env_c.act_dim, is_discrete=True, cfg=AgentConfig(variant="dynaplastic_full", hidden_size=96, rollout_len=64, ppo_epochs=3, seed=seed))
        log_c = JSONLExperimentLogger(
            ROOT / "results" / "raw_logs" / f"phase2_smoke_cog_seed{seed}.jsonl",
            config={"suite": "cognitive_smoke", "env": "PerceptualDecisionMaking-v0", "variant": "dynaplastic_full", "seed": seed},
            seed=seed,
            repo_root=ROOT,
            source_file=__file__,
        )
        cog_results.append(collect_and_update(ag_c, env_c, n_rollouts=8, rollout_len=64, seed=seed, logger=log_c))
        env_c.close()

        env_m = NonStationaryMotorWrapper("Reacher-v4", episodes_per_regime=5, seed=seed)
        obs_dm = int(np.prod(env_m.observation_space.shape))
        act_dm = int(np.prod(env_m.action_space.shape))
        ag_m = DynaPlasticAgent(obs_dm, act_dm, is_discrete=False, cfg=AgentConfig(variant="dynaplastic_full", hidden_size=96, rollout_len=64, ppo_epochs=3, seed=seed))
        log_m = JSONLExperimentLogger(
            ROOT / "results" / "raw_logs" / f"phase2_smoke_mot_seed{seed}.jsonl",
            config={"suite": "motor_smoke", "env": "Reacher-v4", "variant": "dynaplastic_full", "seed": seed},
            seed=seed,
            repo_root=ROOT,
            source_file=__file__,
        )
        mot_results.append(collect_and_update(ag_m, env_m, n_rollouts=8, rollout_len=64, seed=seed, logger=log_m))
        env_m.close()

    out = {
        "target_params_cognitive": target_cog,
        "param_table_cognitive": param_table_cog,
        "target_params_motor": target_mot,
        "sac_matched_hidden": sac_best_h,
        "sac_params": sac_params,
        "sac_rel_diff_pct": round(100.0 * (sac_params - target_mot) / target_mot, 3),
        "smoke_cognitive": cog_results,
        "smoke_motor": mot_results,
        "mean_sec_per_512_steps_cog": float(np.mean([r["elapsed_sec"] for r in cog_results])),
        "mean_sec_per_512_steps_mot": float(np.mean([r["elapsed_sec"] for r in mot_results])),
    }
    out_path = ROOT / "results" / "metrics" / "phase2_smoke_test.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
