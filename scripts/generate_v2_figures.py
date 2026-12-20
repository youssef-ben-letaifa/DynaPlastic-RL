"""Generate v2 confirmatory & stats-audit publication figures (no hardcoded Fig. N prefix).

Creates:
  results/figures/fig19_v2_confirmatory_continual_and_rescue.{pdf,png}
  results/figures/fig20_delay_replication_oblique_leace_and_lmm.{pdf,png}
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.visualization.prima_style import apply_prima_rc, panel_label, save_prima_fig

METRICS = ROOT / "results" / "metrics"
FIGS = ROOT / "results" / "figures"

C_COG = "#3B82D6"      # Azure
C_MOT = "#219E8F"      # Teal
C_DEL = "#E58E3C"      # Warm Amber
C_IBL = "#D93D94"      # Magenta
C_MAZE = "#7B52C7"     # Violet
C_HERO = "#1A1D24"     # Charcoal
C_GRAY = "#6B7280"
C_LIGHT = "#E5E7EB"
C_RED = "#C62828"

LABELS = {
    "dynaplastic_v2": "DynaPlastic v2 (n=2, shift)",
    "dynaplastic_v2_multibank": "DP v2 Multi-bank (n=1,2,3)",
    "dynaplastic_v2_noshift": "DP v2 No-shift (n=2, λ=0.1)",
    "ppo_gamma2": "PPO-Gamma2 (n=2, λ=0)",
    "c_chain_tuned": "C-CHAIN tuned (λ=0.01)",
    "ppo_lstm": "PPO-LSTM (matched)",
    "dynaplastic_full": "DP v1 (n=3, λ=0.1)",
    "fixed_cet": "Fixed-CET (v1)",
    "untrained_random_rnn": "Untrained RNN",
    "ppo_gru": "PPO-GRU",
    "c_chain": "C-CHAIN (λ=0.1)",
    "continual_backprop": "Continual-BP",
    "l2_init": "L2-Init",
}


def _color_for(k: str) -> str:
    if k == "dynaplastic_v2":
        return C_HERO
    if k == "dynaplastic_v2_multibank":
        return C_MAZE
    if k == "ppo_gamma2":
        return C_MOT
    if k == "dynaplastic_v2_noshift":
        return C_DEL
    if k == "c_chain_tuned":
        return C_COG
    if k == "ppo_lstm":
        return "#0EA5E9"
    if k == "dynaplastic_full":
        return C_RED
    if k == "fixed_cet":
        return "#14B8A6"
    return "#9CA3AF"


def make_fig19(v2: dict[str, Any], v2_deep: list[dict[str, Any]], v1_deep: list[dict[str, Any]]) -> None:
    fig = plt.figure(figsize=(14.4, 9.2))
    gs = gridspec.GridSpec(2, 2, wspace=0.32, hspace=0.40)

    # Panel a: Combined 6-task rliable IQM forest plot (v1 + v2, 50,000 reps)
    ax = fig.add_subplot(gs[0, 0])
    panel_label(ax, "a", x=-0.30, y=1.06)
    s6 = v2["rliable_combined_6tasks_v2"]["summary_by_algo"]
    ranked = sorted(s6.items(), key=lambda kv: kv[1]["iqm"], reverse=True)
    y = np.arange(len(ranked))
    for yi, (k, v) in zip(y, ranked):
        col = _color_for(k)
        lo, hi = v["iqm_ci"]
        ax.plot([lo, hi], [yi, yi], color=col, lw=2.2, alpha=0.88)
        ax.scatter(v["iqm"], yi, s=62 if k == "dynaplastic_v2" else 38, color=col, edgecolor="white", lw=0.6, zorder=4)
        ax.text(hi + 0.008, yi, f"{v['iqm']:.3f}", va="center", fontsize=6.0, color=C_HERO, fontweight="bold" if k == "dynaplastic_v2" else "normal")
    ax.axvline(s6["dynaplastic_full"]["iqm"], color=C_RED, ls=":", lw=1.0, alpha=0.75, label="DP v1 baseline")
    ax.set_yticks(y)
    ax.set_yticklabels([LABELS.get(k, k) for k, _ in ranked], fontsize=6.3)
    ax.invert_yaxis()
    all_lo = min(v["iqm_ci"][0] for _, v in ranked)
    all_hi = max(v["iqm_ci"][1] for _, v in ranked)
    ax.set_xlim(max(0.0, all_lo - 0.03), min(1.0, all_hi + 0.08))
    ax.set_xlabel("Per-task normalized 6-task IQM (95% stratified CI, 50k reps)")
    ax.set_title("Confirmatory 6-task continual RL IQM (v1 + v2, exact seeds 0–9)", fontsize=9.0, fontweight="bold")
    ax.legend(loc="lower right", fontsize=6.2)
    ax.grid(axis="x")

    # Panel b: Deep-horizon 48-rollout PDM reversal rescue
    ax = fig.add_subplot(gs[0, 1])
    panel_label(ax, "b", x=-0.28, y=1.06)
    dpdm = v2["deep_rescue_summary"]["PerceptualDecisionMaking-v0"]
    order_b = sorted(dpdm.items(), key=lambda kv: kv[1]["mean_final_q_return"], reverse=True)
    yb = np.arange(len(order_b))
    for yi, (k, v) in zip(yb, order_b):
        col = _color_for(k)
        ax.barh(yi, v["mean_final_q_return"], color=col, height=0.68, edgecolor="white", lw=0.5, alpha=0.92)
        sem_b = v["std_final_q_return"] / np.sqrt(max(1, v["n_seeds"]))
        ax.errorbar(v["mean_final_q_return"], yi, xerr=sem_b, fmt="none", ecolor=C_HERO, lw=0.9, capsize=2)
        ax.text(max(0.0, v["mean_final_q_return"] + sem_b) + 0.014, yi, f"{v['mean_final_q_return']:.3f}  (rank={v['mean_final_eff_rank']:.2f})", va="center", fontsize=5.8, color=C_HERO)
    ax.set_yticks(yb)
    ax.set_yticklabels([LABELS.get(k, k) for k, _ in order_b], fontsize=6.2)
    ax.invert_yaxis()
    ax.set_xlim(min(0.0, min(v["mean_final_q_return"] for _, v in order_b) - 0.05), 0.85)
    ax.set_xlabel("Final-quarter return ± s.e.m. (n=6 seeds, 48 rollouts)")
    ax.set_title("Deep-horizon PDM reversal rescue & effective rank", fontsize=9.0, fontweight="bold")
    ax.grid(axis="x")

    # Panel c: Zero-shot 2.5x motor transfer retention ratio
    ax = fig.add_subplot(gs[1, 0])
    panel_label(ax, "c", x=-0.26, y=1.06)
    ts = v2["transfer_summary_v2"]
    ranked_t = sorted(ts.items(), key=lambda kv: kv[1]["mean_retention_ratio"], reverse=True)
    yt = np.arange(len(ranked_t))
    for yi, (k, v) in zip(yt, ranked_t):
        col = _color_for(k)
        ax.barh(yi, v["mean_retention_ratio"], color=col, height=0.68, edgecolor="white", lw=0.5)
        ax.text(v["mean_retention_ratio"] + 0.012, yi, f"{v['mean_retention_ratio']:.3f} (Δ={v['mean_transfer_gap']:+.2f})", va="center", fontsize=5.7, color=C_HERO)
    ax.axvline(1.0, color=C_GRAY, ls="--", lw=0.9)
    ax.set_yticks(yt)
    ax.set_yticklabels([LABELS.get(k, k) for k, _ in ranked_t], fontsize=6.2)
    ax.invert_yaxis()
    ax.set_xlim(0.72, 1.24)
    ax.set_xlabel("Retention |R_src| / |R_target| (note: check absolute R_src too!)")
    ax.set_title("Zero-shot 2.5× retention ratio & ΔGAP_e (both motor tasks)", fontsize=9.0, fontweight="bold")
    ax.grid(axis="x")

    # Panel d: Effective-rank trajectories on 48-rollout PDM (ReLU vs Smooth-Leaky!)
    ax = fig.add_subplot(gs[1, 1])
    panel_label(ax, "d", x=-0.14, y=1.06)
    merged_deep = v1_deep + v2_deep
    for k, ls in (("c_chain_tuned", "-"), ("fixed_cet", "--"), ("ppo_gamma2", "-."), ("dynaplastic_v2_multibank", "-"), ("dynaplastic_v2", "--"), ("dynaplastic_full", ":")):
        sub = [r for r in merged_deep if r["env_name"] == "PerceptualDecisionMaking-v0" and r["variant"] == k and r.get("traj_eff_rank")]
        if not sub:
            continue
        arr = np.asarray([r["traj_eff_rank"] for r in sub], dtype=np.float64)
        mu = arr.mean(axis=0)
        sem = arr.std(axis=0) / np.sqrt(max(1, arr.shape[0]))
        xr = np.arange(1, len(mu) + 1)
        col = _color_for(k)
        ax.plot(xr, mu, color=col, lw=2.0 if k == "dynaplastic_v2" else 1.5, ls=ls, label=LABELS.get(k, k))
        ax.fill_between(xr, mu - sem, mu + sem, color=col, alpha=0.12)
    ax.set_xlabel("Rollout index (48 continual rollouts)")
    ax.set_ylabel("Roy–Vetterli effective rank")
    ax.set_title("PDM spectral effective-rank trajectories (mean ± s.e.m., n=6)", fontsize=9.0, fontweight="bold")
    ax.legend(loc="best", fontsize=6.0)
    ax.grid(True)

    fig.suptitle("DynaPlastic-RL v2 confirmatory suite: shift-gated churn, Gamma isolation & matched baselines", x=0.02, y=0.985, ha="left", fontsize=11.0, fontweight="bold", color=C_HERO)
    save_prima_fig(fig, FIGS, "fig19_v2_confirmatory_continual_and_rescue")


def make_fig20(v2: dict[str, Any], sa: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(14.4, 8.8))
    gs = gridspec.GridSpec(2, 2, wspace=0.30, hspace=0.40)

    # Panel a: Cross-task delay-credit replication on DelayComparison-v0
    ax = fig.add_subplot(gs[0, 0])
    panel_label(ax, "a", x=-0.14, y=1.06)
    drep = v2["delay_comparison_replication"]
    delays = [10, 50, 100, 250]
    xd = np.arange(len(delays))
    style_map = {
        "v1_order1": ("Order n=1 (exp.)", "#9CA3AF", ":"),
        "v1_order2": ("Order n=2 (Gamma)", C_MOT, "-"),
        "v1_order3": ("Order n=3 (Gamma)", C_DEL, "--"),
        "v1_order4": ("Order n=4 (Gamma)", C_IBL, "-."),
        "dynaplastic_v2": ("DP v2 (n=2, shift)", C_HERO, "-"),
        "dynaplastic_v2_multibank": ("DP v2 Multi-bank", C_MAZE, "-"),
    }
    for k, (lbl, col, ls) in style_map.items():
        if k not in drep:
            continue
        mu = [drep[k][str(d)]["mean"] for d in delays]
        se = [drep[k][str(d)]["std"] / np.sqrt(max(1, drep[k][str(d)]["n"])) for d in delays]
        ax.errorbar(xd, mu, yerr=se, color=col, ls=ls, lw=2.2 if "v2" in k else 1.6, marker="o", ms=4.5, capsize=2.5, label=lbl)
    ax.set_xticks(xd); ax.set_xticklabels([f"T={d}" for d in delays])
    ax.set_ylabel("Final-quarter return ± s.e.m. (n=6)")
    ax.set_title("Cross-task delay replication: DelayComparison-v0", fontsize=9.0, fontweight="bold")
    ax.legend(loc="best", fontsize=6.1, ncol=2)
    ax.grid(True)

    # Panel b: Orthogonal vs Exact Oblique LEACE (Belrose et al., 2023) on real IBL
    ax = fig.add_subplot(gs[0, 1])
    panel_label(ax, "b", x=-0.14, y=1.06)
    lc = sa["leace_orthogonal_vs_oblique_ibl"]
    mods = ["dynaplastic_full", "fixed_cet", "ppo_gru", "untrained_random_rnn"]
    m_lbls = ["DP v1", "Fixed-CET", "PPO-GRU", "Untr. RNN"]
    xm = np.arange(len(mods))
    w = 0.34
    orth_v = [lc[m]["orthogonal_retained_task_ratio"] * 100.0 for m in mods]
    obl_v = [lc[m]["oblique_leace_retained_task_ratio"] * 100.0 for m in mods]
    b1 = ax.bar(xm - w / 2, orth_v, width=w, color=C_RED, alpha=0.85, edgecolor="white", label="Orthogonal mean erasure")
    b2 = ax.bar(xm + w / 2, obl_v, width=w, color=C_IBL, alpha=0.92, edgecolor="white", label="Exact oblique LEACE (2023)")
    for xi, v1, v2v in zip(xm, orth_v, obl_v):
        ax.text(xi - w / 2, v1 + 1.1, f"{v1:.1f}%", ha="center", fontsize=6.1, color=C_HERO)
        ax.text(xi + w / 2, v2v + 1.1, f"{v2v:.1f}%", ha="center", fontsize=6.1, color=C_HERO, fontweight="bold")
    ax.set_xticks(xm); ax.set_xticklabels(m_lbls)
    ax.set_ylim(0, 50)
    ax.set_ylabel("Retained task-condition variance (%)")
    ax.set_title("IBL Identity Trap: orthogonal vs. exact oblique LEACE", fontsize=9.0, fontweight="bold")
    ax.legend(loc="upper right", fontsize=6.4)
    ax.grid(axis="y")

    # Panel c: Within-animal vs LOMO (11->1) vs 5-fold GroupKFold on real IBL
    ax = fig.add_subplot(gs[1, 0])
    panel_label(ax, "c", x=-0.14, y=1.06)
    wc = sa["ibl_within_vs_cross_animal"]
    w3 = 0.25
    wa_v = [wc[m]["within_animal_5fold_r"] for m in mods]
    lm_v = [wc[m]["lomo_11to1_mean_r"] for m in mods]
    gk_v = [wc[m]["group_kfold_5fold_r"] for m in mods]
    ax.bar(xm - w3, wa_v, width=w3, color=C_MOT, edgecolor="white", label="Within-animal 5-fold")
    ax.bar(xm, lm_v, width=w3, color=C_COG, edgecolor="white", label="LOMO (11→1 mice)")
    ax.bar(xm + w3, gk_v, width=w3, color=C_DEL, edgecolor="white", label="5-fold GroupKFold")
    ax.axhline(0.0, color=C_HERO, lw=0.8)
    ax.set_xticks(xm); ax.set_xticklabels(m_lbls)
    ax.set_ylim(-0.195, 0.108)
    ax.set_ylabel("Held-out Ridge r")
    ax.set_title("IBL validation-split sensitivity (ICC = 0.955, 12 mice)", fontsize=9.0, fontweight="bold")
    ax.legend(loc="lower center", ncol=3, fontsize=5.9, frameon=True, facecolor="white", framealpha=0.92)
    ax.grid(axis="y")

    # Panel d: Causal Reacher-v4 2.0x mass PCA-subspace torque-damping proof (H5)
    ax = fig.add_subplot(gs[1, 1])
    panel_label(ax, "d", x=-0.14, y=1.06)
    pc = sa["reacher_2x_subspace_torque_ablation"]["top_pcs"]
    fr = [p["fraction"] * 100.0 for p in pc]
    ret = [p["shifted_return_mean"] for p in pc]
    a2 = [p["mean_action_sq_norm"] for p in pc]
    dist = [p["mean_tip_dist"] for p in pc]
    ln1 = ax.plot(fr, ret, color=C_HERO, lw=2.2, marker="o", label="Shifted return (higher = less penalty)")
    ax.set_xlabel("Top-8 PC subspace ablated (%)")
    ax.set_ylabel("Shifted episode return", color=C_HERO)
    ax.grid(True)

    ax_r = ax.twinx()
    ln2 = ax_r.plot(fr, a2, color=C_RED, lw=2.0, ls="--", marker="s", label="Mean action ||a||² (torque cost)")
    ln3 = ax_r.plot(fr, [d * 0.25 for d in dist], color=C_MAZE, lw=1.8, ls=":", marker="^", label="Tip distance (×0.25 m scale)")
    ax_r.set_ylabel("Action ||a||² / scaled tip dist.", color=C_RED)
    lns = ln1 + ln2 + ln3
    ax.legend(lns, [l.get_label() for l in lns], loc="center left", fontsize=6.0, frameon=True, facecolor="white", framealpha=0.92)
    ax.set_title("Reacher-v4 2.0× torque-damping artifact proof (top-PC ablation)", fontsize=9.0, fontweight="bold")

    fig.suptitle("Cross-task delay replication, exact oblique LEACE, IBL split sensitivity & causal torque-damping audit", x=0.02, y=0.985, ha="left", fontsize=10.6, fontweight="bold", color=C_HERO)
    save_prima_fig(fig, FIGS, "fig20_delay_replication_oblique_leace_and_lmm")


def main() -> None:
    apply_prima_rc()
    v2 = json.loads((METRICS / "v2_confirmatory_summary.json").read_text(encoding="utf-8"))
    v2_deep = json.loads((METRICS / "v2_deep_rescue_runs.json").read_text(encoding="utf-8"))
    v1_deep = json.loads((METRICS / "deep_continual_study.json").read_text(encoding="utf-8"))
    sa = json.loads((METRICS / "v2_stats_and_leace_audit.json").read_text(encoding="utf-8"))
    make_fig19(v2, v2_deep, v1_deep)
    make_fig20(v2, sa)
    print("Generated fig19 and fig20 cleanly.")


if __name__ == "__main__":
    main()
