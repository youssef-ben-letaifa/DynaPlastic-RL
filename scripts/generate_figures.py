"""Phase 5: Generate 6 publication-grade figures (Vector PDF + 300 DPI PNG).

Strict provenance rule: every quantitative value plotted is loaded directly
from saved JSON/CSV artifacts in results/metrics/. Uses the colorblind-safe
Okabe-Ito palette and clean Nature-style typography (no chartjunk).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = ROOT / "results" / "metrics"
FIG_DIR = ROOT / "results" / "figures"

# Colorblind-safe Okabe-Ito palette
PALETTE = {
    "dynaplastic_full": "#0072B2",   # Strong blue
    "wo_dp_cet": "#56B4E9",          # Sky blue
    "wo_or_hp": "#009E73",           # Bluish green
    "wo_lr_ncg": "#CC79A7",          # Reddish purple
    "ppo_gru": "#E69F00",            # Orange
    "continual_backprop": "#D55E00", # Vermilion
    "l2_init": "#7F7F7F",            # Neutral gray
    "c_chain": "#F0E442",            # Yellow
    "fixed_cet": "#8C564B",          # Brown
    "sac": "#17BECF",                # Teal
    "untrained_random_rnn": "#333333",
    "iaaft_surrogate": "#999999",
}

LABELS = {
    "dynaplastic_full": "DynaPlastic-RL",
    "wo_dp_cet": "w/o DP-CET",
    "wo_or_hp": "w/o OR-HP",
    "wo_lr_ncg": "w/o LR-NCG",
    "ppo_gru": "PPO-GRU",
    "continual_backprop": "Continual-BP",
    "l2_init": "L2-Init",
    "c_chain": "C-CHAIN",
    "fixed_cet": "Fixed-CET",
    "sac": "SAC",
    "untrained_random_rnn": "Untrained RNN",
    "iaaft_surrogate": "IAAFT Surrogate",
}


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.2,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


def _save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {stem}.pdf / .png")


def make_fig1_architecture() -> None:
    """Fig. 1: DynaPlastic-RL architectural schematic & biological circuit mapping."""
    fig, ax = plt.subplots(figsize=(10.0, 4.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec="#222222", lw=1.2):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="top", fontsize=8.8, fontweight="bold", color="#111111")
        ax.text(x + w / 2, y + h / 2 - 0.14, body, ha="center", va="center", fontsize=7.0, color="#222222")

    def arrow(x0, y0, x1, y1, color="#333333", style="->", lw=1.2, rad=0.0):
        ax.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(arrowstyle=style, color=color, lw=lw, connectionstyle=f"arc3,rad={rad}"),
        )

    # Biological mapping header strip
    ax.text(5.0, 4.18, "DynaPlastic-RL: Homeostatic Neuromodulated Plasticity for Continual Closed-Loop Control", ha="center", va="center", fontsize=11, fontweight="bold")
    ax.text(5.0, 3.88, "Sensory Cortex / Input   ->   PFC-BG-Motor Recurrent Trunk   ->   Hippocampal BTSP & Homeostatic Turnover", ha="center", va="center", fontsize=7.8, color="#555555", style="italic")

    # Left: Input & Encoder with Smooth-Leaky
    box(0.25, 1.85, 1.55, 1.25, "Observation", "Task cues / kinematics\nNon-stationary stream\n(Shifts & fatigue)", "#EEF3F8", "#0072B2")
    box(2.15, 1.85, 1.65, 1.25, "Smooth-Leaky\nEncoder", "f(x) = ax + (1-a)/b * sp(bx)\nStrict f'(x) > a > 0\nZero dead-unit collapse", "#E6F4EE", "#009E73")

    # Center: Compact GRU + LR-NCG
    box(4.20, 1.85, 1.95, 1.25, "Recurrent Trunk\n(GRU, 64-128 units)", "Systems-neuro scale\n~50k-200k params\nAuton. dynamics h_t", "#E3EEF7", "#0072B2")
    box(4.20, 0.35, 1.95, 1.08, "LR-NCG Pathway\n(Neuromodulation)", "Low-rank gain/bias\ngamma = 1+U tanh(Vc)\nTonic RPE/uncertainty", "#F6E7F0", "#CC79A7")

    # Right: Actor & Quantile Critic
    box(6.60, 2.40, 1.45, 0.85, "Policy Head", "Discrete / Gaussian\nClosed-loop action a_t", "#FFF4E5", "#E69F00")
    box(6.60, 1.30, 1.45, 0.85, "Quantile Critic", "M quantiles q_t\nMean V_t + spread\nsigma_RPE surprise", "#FFF4E5", "#E69F00")

    # Far Right: DP-CET & OR-HP
    box(8.35, 2.10, 1.45, 1.30, "DP-CET Bank\n(BTSP Cascade)", "Gamma kernel\ng(t) ~ t^(n-1) e^(-at)\nLocal sigma_RPE gate\nNo trial perturb.", "#FDECE6", "#D55E00")
    box(8.35, 0.45, 1.45, 1.28, "OR-HP Monitor\n(Homeostasis)", "Opt. Readiness r_i\n+ C-CHAIN churn reg.\nZero-shock turnover\nwhen r_i < thresh.", "#E6F4EE", "#009E73")

    # Bottom: 4-Axis Eval banner
    box(0.25, 0.45, 3.55, 0.98, "4-Axis Evaluation (Beyond Passive R^2)", "1) Noise-ceiling disjoint Ridge  2) Partial RSA & DSA\n3) Causal lesions & LEACE Identity Trap  4) Hier. bootstrap", "#F5F5F5", "#666666", lw=1.0)

    # Arrows (clean non-overlapping corridors)
    arrow(1.80, 2.48, 2.15, 2.48, "#0072B2")
    arrow(3.80, 2.48, 4.20, 2.48, "#009E73")
    arrow(6.15, 2.75, 6.60, 2.82, "#0072B2")
    arrow(6.15, 2.20, 6.60, 1.72, "#0072B2")
    arrow(6.60, 1.52, 6.15, 0.96, "#CC79A7", rad=0.05)  # tonic RPE to LR-NCG
    arrow(5.17, 1.43, 5.17, 1.85, "#CC79A7")  # LR-NCG modulates GRU
    arrow(8.05, 1.72, 8.35, 2.55, "#D55E00")  # surprise -> DP-CET
    arrow(8.35, 3.15, 5.20, 3.15, "#D55E00", rad=0.14)  # credit -> trunk
    # OR-HP -> Smooth-Leaky routed cleanly along the top corridor above heads/trunk? No, straight beneath LR-NCG!
    ax.plot([8.35, 8.15, 8.15, 2.98, 2.98], [0.65, 0.65, 0.14, 0.14, 1.85], color="#009E73", lw=1.2)
    ax.annotate("", xy=(2.98, 1.85), xytext=(2.98, 1.70), arrowprops=dict(arrowstyle="->", color="#009E73", lw=1.2))

    ax.text(5.17, 3.48, "Local credit assignment (DP-CET)", ha="center", fontsize=6.8, color="#D55E00", fontweight="bold")
    ax.text(7.28, 0.96, "Slow tonic\nRPE / uncert.", ha="center", va="center", fontsize=6.2, color="#CC79A7")
    ax.text(5.55, 0.21, "Targeted zero-shock turnover (OR-HP)", ha="center", fontsize=6.2, color="#009E73", fontweight="bold")

    fig.tight_layout()
    _save_fig(fig, "fig1_architecture")


def make_fig2_rliable(p3: dict[str, Any]) -> None:
    """Fig. 2: rliable IQM, Optimality Gap, Performance Profiles, and PoI with 95% CIs."""
    rl = p3["rliable_combined_6tasks"]
    summary = rl["summary_by_algo"]
    order = sorted(summary.keys(), key=lambda k: summary[k]["iqm"], reverse=True)

    fig, axes = plt.subplots(1, 4, figsize=(13.0, 3.7), gridspec_kw={"width_ratios": [1.15, 1.15, 1.35, 1.25]})
    y = np.arange(len(order))

    # Panel A: IQM
    ax = axes[0]
    for i, k in enumerate(order):
        v = summary[k]["iqm"]
        lo, hi = summary[k]["iqm_ci"]
        ax.errorbar(v, i, xerr=[[v - lo], [hi - v]], fmt="o", color=PALETTE.get(k, "#555"), ecolor=PALETTE.get(k, "#555"), capsize=2.5, markersize=5.2, lw=1.4)
    ax.set_yticks(y)
    ax.set_yticklabels([LABELS.get(k, k) for k in order])
    ax.invert_yaxis()
    ax.set_xlabel("Normalized IQM (95% CI)")
    ax.set_title("a  IQM (6 tasks, n=10 seeds)")
    ax.grid(axis="x", alpha=0.25)

    # Panel B: Optimality Gap (lower is better)
    ax = axes[1]
    for i, k in enumerate(order):
        v = summary[k]["optimality_gap"]
        lo, hi = summary[k]["optimality_gap_ci"]
        ax.errorbar(v, i, xerr=[[v - lo], [hi - v]], fmt="s", color=PALETTE.get(k, "#555"), ecolor=PALETTE.get(k, "#555"), capsize=2.5, markersize=4.8, lw=1.4)
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.invert_yaxis()
    ax.set_xlabel("Optimality Gap (lower better)")
    ax.set_title("b  Optimality Gap (95% CI)")
    ax.grid(axis="x", alpha=0.25)

    # Panel C: Performance Profiles
    ax = axes[2]
    prof = rl["performance_profiles"]
    tau = np.asarray(prof["tau_grid"])
    show_algos = [k for k in ("dynaplastic_full", "ppo_gru", "continual_backprop", "c_chain", "fixed_cet", "untrained_random_rnn") if k in prof["algos"]]
    for k in show_algos:
        d = prof["algos"][k]
        fr = np.asarray(d["fraction"])
        ax.plot(tau, fr, label=LABELS.get(k, k), color=PALETTE.get(k, "#555"), lw=1.8 if k == "dynaplastic_full" else 1.2)
        if k in ("dynaplastic_full", "ppo_gru"):
            ax.fill_between(tau, d["ci_low"], d["ci_high"], color=PALETTE.get(k, "#555"), alpha=0.14)
    ax.set_xlabel("Normalized Score Threshold τ")
    ax.set_ylabel("Fraction of Runs ≥ τ")
    ax.set_title("c  Performance Profiles")
    ax.legend(loc="lower left", fontsize=6.5)
    ax.grid(alpha=0.25)

    # Panel D: Probability of Improvement P(DynaPlastic-RL > X)
    ax = axes[3]
    poi = rl["probability_of_improvement"]
    p_keys = sorted(poi.keys(), key=lambda k: poi[k]["probability_of_improvement"], reverse=True)
    for i, pk in enumerate(p_keys):
        other = pk.split("_vs_")[1]
        v = poi[pk]["probability_of_improvement"]
        lo, hi = poi[pk]["ci_95"]
        col = "#0072B2" if lo > 0.5 else ("#D55E00" if hi < 0.5 else "#666666")
        ax.errorbar(v, i, xerr=[[v - lo], [hi - v]], fmt="D", color=col, ecolor=col, capsize=2.5, markersize=4.5, lw=1.3)
    ax.axvline(0.5, ls="--", color="#333333", lw=0.9)
    ax.set_yticks(np.arange(len(p_keys)))
    ax.set_yticklabels([LABELS.get(pk.split("_vs_")[1], pk.split("_vs_")[1]) for pk in p_keys], fontsize=7.0)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("P(DynaPlastic-RL > X)")
    ax.set_title("d  Probability of Improvement")
    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    _save_fig(fig, "fig2_rliable_continual_rl")


def make_fig3_delay_and_diagnostics(p3: dict[str, Any], bptt_rows: list[dict[str, Any]], delay_rl: list[dict[str, Any]], cog_runs: list[dict[str, Any]], mot_runs: list[dict[str, Any]]) -> None:
    """Fig. 3: Delayed credit assignment & Optimization Readiness vs. Effective Rank."""
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6))

    # Panel A: Exact BPTT cosine similarity vs reward delay T
    ax = axes[0]
    delays = sorted(set(int(r["delay"]) for r in bptt_rows))
    for key, label, col, ls in (
        ("dp_cet_cosine", "DP-CET (local gated)", PALETTE["dynaplastic_full"], "-"),
        ("fixed_cet_cosine", "Fixed-CET (ungated)", PALETTE["fixed_cet"], "--"),
        ("gae_cosine", "GAE(λ)", PALETTE["ppo_gru"], ":"),
    ):
        means = [np.mean([r[key] for r in bptt_rows if int(r["delay"]) == d]) for d in delays]
        stds = [np.std([r[key] for r in bptt_rows if int(r["delay"]) == d]) / np.sqrt(max(1, sum(1 for r in bptt_rows if int(r["delay"]) == d))) for d in delays]
        ax.errorbar(delays, means, yerr=stds, label=label, color=col, ls=ls, marker="o", capsize=2.5, lw=1.6, markersize=4.5)
    ax.set_xscale("log")
    ax.set_xticks(delays)
    ax.set_xticklabels([str(d) for d in delays])
    ax.set_xlabel("Reward Delay T (steps)")
    ax.set_ylabel("Cosine Sim. to Exact BPTT")
    ax.set_title("a  Local Gradient Alignment vs Delay")
    ax.legend(loc="best")
    ax.grid(alpha=0.25)

    # Panel B: Delayed-reward RL final return vs delay T
    ax = axes[1]
    for v in ("dynaplastic_full", "fixed_cet", "ppo_gru"):
        means, sems = [], []
        for d in delays:
            vals = [r["final_quarter_return"] for r in delay_rl if r["variant"] == v and int(r["reward_delay"]) == d]
            means.append(np.mean(vals) if vals else np.nan)
            sems.append(np.std(vals) / np.sqrt(max(1, len(vals))) if vals else 0.0)
        ax.errorbar(delays, means, yerr=sems, label=LABELS.get(v, v), color=PALETTE[v], marker="s", capsize=2.5, lw=1.6, markersize=4.5)
    ax.set_xscale("log")
    ax.set_xticks(delays)
    ax.set_xticklabels([str(d) for d in delays])
    ax.set_xlabel("Reward Delay T (steps)")
    ax.set_ylabel("Final-Quarter Return")
    ax.set_title("b  Continual RL Under Reward Delay")
    ax.legend(loc="best")
    ax.grid(alpha=0.25)

    # Panel C: Optimization Readiness vs Effective Rank predicting recovery failure
    ax = axes[2]
    diag = p3["plasticity_diagnostic_correlations"]
    cats = ["Readiness\n(Fail Rate)", "Eff. Rank\n(Fail Rate)", "Readiness\n(Rec. Eps)", "Eff. Rank\n(Rec. Eps)"]
    vals = [
        diag["readiness_vs_failed_recovery_spearman"],
        diag["eff_rank_vs_failed_recovery_spearman"],
        diag["readiness_vs_recovery_eps_spearman"],
        diag["eff_rank_vs_recovery_eps_spearman"],
    ]
    pvals = [
        diag["readiness_vs_failed_recovery_p"],
        diag["eff_rank_vs_failed_recovery_p"],
        diag["readiness_vs_recovery_eps_p"],
        diag["eff_rank_vs_recovery_eps_p"],
    ]
    cols = [PALETTE["dynaplastic_full"], PALETTE["l2_init"], PALETTE["dynaplastic_full"], PALETTE["l2_init"]]
    bars = ax.bar(np.arange(len(cats)), vals, color=cols, alpha=0.88, edgecolor="#222", lw=0.7)
    ax.axhline(0.0, color="#222", lw=0.8)
    for b, v, p in zip(bars, vals, pvals):
        y_off = 0.03 if v >= 0 else -0.04
        ax.text(b.get_x() + b.get_width() / 2, v + y_off, f"ρ={v:.2f}\np={p:.2g}", ha="center", va="bottom" if v >= 0 else "top", fontsize=6.3)
    ax.set_xticks(np.arange(len(cats)))
    ax.set_xticklabels(cats, fontsize=6.8)
    ax.set_ylabel("Spearman ρ (n=" + str(diag["n_runs"]) + " runs)")
    ax.set_title("c  Plasticity Diagnostic Prediction")
    ax.set_ylim(min(-0.70, min(vals) - 0.22), max(0.26, max(vals) + 0.18))
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    _save_fig(fig, "fig3_delay_credit_and_diagnostics")


def make_fig4_brain_alignment(p4: dict[str, Any]) -> None:
    """Fig. 4: Beyond Passive R^2 — IBL & MC_Maze 4-axis alignment vs Null Controls."""
    ds_keys = [k for k in p4["datasets"] if isinstance(p4["datasets"][k], dict) and "models" in p4["datasets"][k]]
    if not ds_keys:
        print("Skipping Fig. 4 (no datasets in phase4_alignment.json)")
        return

    n_ds = len(ds_keys)
    fig, axes = plt.subplots(n_ds, 3, figsize=(11.8, 3.3 * n_ds), squeeze=False)
    for row_i, dk in enumerate(ds_keys):
        ds = p4["datasets"][dk]
        models = ds["models"]
        order = [m for m in ("dynaplastic_full", "ppo_gru", "continual_backprop", "c_chain", "fixed_cet", "wo_lr_ncg", "untrained_random_rnn", "iaaft_surrogate") if m in models]
        x = np.arange(len(order))
        cols = [PALETTE.get(m, "#777") for m in order]

        # Axis 1: Noise-ceiling normalized r
        ax = axes[row_i, 0]
        vals = [models[m]["encoding_disjoint"]["normalized_r"] for m in order]
        ax.bar(x, vals, color=cols, edgecolor="#222", lw=0.6)
        ax.axhline(0.0, color="#222", lw=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS.get(m, m) for m in order], rotation=35, ha="right", fontsize=6.6)
        ax.set_ylabel("Norm. Predictivity (r / ceiling)")
        ax.set_title(f"{dk} ({ds['group_axis']})\nNoise-ceiling Predictivity")
        ax.grid(axis="y", alpha=0.25)

        # Axis 2: Partial RSA
        ax = axes[row_i, 1]
        vals = [models[m]["partial_rsa"]["partial_rsa_spearman"] for m in order]
        ax.bar(x, vals, color=cols, edgecolor="#222", lw=0.6)
        ax.axhline(0.0, color="#222", lw=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS.get(m, m) for m in order], rotation=35, ha="right", fontsize=6.6)
        ax.set_ylabel("Partial RSA (Spearman r)")
        ax.set_title("Confound-Residualized\nPartial RSA")
        ax.grid(axis="y", alpha=0.25)

        # Axis 2b: DSA similarity
        ax = axes[row_i, 2]
        vals = [models[m]["dsa"]["dsa_similarity"] for m in order]
        ax.bar(x, vals, color=cols, edgecolor="#222", lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS.get(m, m) for m in order], rotation=35, ha="right", fontsize=6.6)
        ax.set_ylabel("DSA Similarity (1 - dist)")
        ax.set_title("Dynamical Similarity\n(Procrustes VAR(1))")
        ax.set_ylim(0.0, min(1.05, max(vals) + 0.15))
        ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    _save_fig(fig, "fig4_neural_alignment_beyond_r2")


def make_fig5_causal_lesions(p4: dict[str, Any]) -> None:
    """Fig. 5: Causal in-silico lesioning, counterfactual control slope, & Identity Trap."""
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.6))
    les = p4.get("causal_insilico_lesions")
    if les is not None:
        m_curves = les.get("motor_reacher_lesion_curves")
        curves = m_curves if m_curves is not None else les["lesion_curves"]
        y_key = "shifted_return" if m_curves is not None else "switch_policy_kl"
        y_lab = "Shifted Reacher-v4 Return (2.0× mass)" if m_curves is not None else "Policy KL Shift Under Lesion"
        t_lab = "a  In-Silico Lesion: Motor Shift (Reacher-v4)" if m_curves is not None else "a  In-Silico Lesion: Policy KL Shift"
        # Panel A: Targeted lesioning dissociation
        ax = axes[0]
        for key, label, col, mk in (
            ("neuromod_context", "Neuromod. context (LR-NCG)", PALETTE["wo_lr_ncg"], "o"),
            ("top_recurrent", "Top-activity recurrent", PALETTE["dynaplastic_full"], "s"),
            ("random_recurrent", "Random recurrent", PALETTE["l2_init"], "^"),
        ):
            fr = [r["fraction"] * 100.0 for r in curves[key]]
            sw = [r[y_key] for r in curves[key]]
            ax.plot(fr, sw, label=label, color=col, marker=mk, lw=1.7, markersize=5)
        ax.set_xlabel("Silenced Units (%)")
        ax.set_ylabel(y_lab)
        ax.set_title(t_lab)
        ax.legend(loc="best", fontsize=6.6)
        ax.grid(alpha=0.25)

        # Panel B: Counterfactual control slope
        ax = axes[1]
        cc = les["counterfactual_control"]
        xs = np.asarray(cc["pred_shifts"])
        ys = np.asarray(cc["actual_shifts"])
        ax.scatter(xs, ys, color=PALETTE["dynaplastic_full"], alpha=0.75, s=26, edgecolor="#222", lw=0.4)
        if xs.size >= 2:
            xg = np.linspace(xs.min(), xs.max(), 50)
            ax.plot(xg, cc["slope"] * xg + cc["intercept"], color="#D55E00", lw=1.6, label=f"slope={cc['slope']:.2f}, R²={cc['r2']:.2f}\np={cc['p_two_sided']:.2g}")
        ax.set_xlabel("Predicted Policy Shift (Jacobian)")
        ax.set_ylabel("Actual Closed-Loop Shift")
        ax.set_title("b  Counterfactual Control Slope")
        ax.legend(loc="best", fontsize=6.8)
        ax.grid(alpha=0.25)

    # Panel C: Identity Trap variance decomposition (IBL preferred, else first dataset)
    ax = axes[2]
    ds_keys = [k for k in p4["datasets"] if isinstance(p4["datasets"][k], dict) and "models" in p4["datasets"][k]]
    if ds_keys:
        ds = p4["datasets"][ds_keys[0]]
        models = ds["models"]
        order = [m for m in ("dynaplastic_full", "ppo_gru", "continual_backprop", "c_chain", "untrained_random_rnn") if m in models]
        x = np.arange(len(order))
        w = 0.27
        sv = [models[m]["identity_trap"]["subject_var_frac"] for m in order]
        tv = [models[m]["identity_trap"]["task_var_frac"] for m in order]
        l_tv = [models[m]["identity_trap"]["leace_task_var_frac"] for m in order]
        ax.bar(x - w, sv, width=w, label="Subject var. frac.", color="#D55E00", edgecolor="#222", lw=0.5)
        ax.bar(x, tv, width=w, label="Task var. frac.", color="#0072B2", edgecolor="#222", lw=0.5)
        ax.bar(x + w, l_tv, width=w, label="Task var. (post-LEACE)", color="#009E73", edgecolor="#222", lw=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS.get(m, m) for m in order], rotation=30, ha="right", fontsize=6.8)
        ax.set_ylabel("Fraction of Latent Variance")
        ax.set_title(f"c  Identity Trap Audit ({ds['dataset']})")
        ax.set_ylim(0.0, 0.58)
        ax.legend(loc="upper center", ncol=2, fontsize=5.9, columnspacing=0.8)
        ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    _save_fig(fig, "fig5_causal_lesions_identity_trap")


def make_fig6_ablations_and_failures(p3: dict[str, Any], cog_runs: list[dict[str, Any]], mot_runs: list[dict[str, Any]]) -> None:
    """Fig. 6: Ablation matrix, motor zero-shot transfer gap, and bottom-10% failure modes."""
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.6))

    # Panel A: Ablation IQM comparison (6 tasks combined)
    ax = axes[0]
    rl = p3["rliable_combined_6tasks"]["summary_by_algo"]
    ab_order = [k for k in ("dynaplastic_full", "wo_dp_cet", "wo_or_hp", "wo_lr_ncg", "ppo_gru", "untrained_random_rnn") if k in rl]
    x = np.arange(len(ab_order))
    iqms = [rl[k]["iqm"] for k in ab_order]
    lo_e = [rl[k]["iqm"] - rl[k]["iqm_ci"][0] for k in ab_order]
    hi_e = [rl[k]["iqm_ci"][1] - rl[k]["iqm"] for k in ab_order]
    ax.bar(x, iqms, yerr=[lo_e, hi_e], color=[PALETTE.get(k, "#777") for k in ab_order], capsize=3, edgecolor="#222", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS.get(k, k) for k in ab_order], rotation=28, ha="right", fontsize=7.0)
    ax.set_ylabel("Normalized IQM (95% CI)")
    ax.set_title("a  Ablation Matrix (6 tasks)")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Motor Zero-Shot Transfer Gap Delta(GAP_e)
    ax = axes[1]
    tg = p3["transfer_gap_motor_summary"]
    m_order = [k for k in ("dynaplastic_full", "ppo_gru", "continual_backprop", "l2_init", "c_chain", "fixed_cet", "sac") if k in tg]
    xm = np.arange(len(m_order))
    t_vals = [tg[k]["mean_transfer_gap"] for k in m_order]
    t_errs = [tg[k]["std_transfer_gap"] / np.sqrt(max(1, p3["n_seeds"])) for k in m_order]
    ax.bar(xm, t_vals, yerr=t_errs, color=[PALETTE.get(k, "#777") for k in m_order], capsize=2.5, edgecolor="#222", lw=0.6)
    ax.axhline(0.0, color="#222", lw=0.8)
    ax.set_xticks(xm)
    ax.set_xticklabels([LABELS.get(k, k) for k in m_order], rotation=30, ha="right", fontsize=6.8)
    ax.set_ylabel("Zero-Shot ΔGAPₑ (target − source)")
    ax.set_title("b  Motor Perturbation Transfer Gap")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Worst-case bottom-10% returns across cognitive suite (transparent failure modes)
    ax = axes[2]
    cog_rl = p3["rliable_cognitive"]["summary_by_algo"]
    w_order = [k for k in ("dynaplastic_full", "wo_dp_cet", "wo_or_hp", "wo_lr_ncg", "ppo_gru", "continual_backprop", "c_chain", "fixed_cet") if k in cog_rl]
    xw = np.arange(len(w_order))
    w_means = [cog_rl[k]["raw_bottom_10pct_mean"] for k in w_order]
    o_means = [cog_rl[k]["raw_mean"] for k in w_order]
    w_bar = 0.36
    ax.bar(xw - w_bar / 2, o_means, width=w_bar, label="Overall mean", color="#0072B2", alpha=0.85, edgecolor="#222", lw=0.5)
    ax.bar(xw + w_bar / 2, w_means, width=w_bar, label="Bottom-10% mean", color="#D55E00", alpha=0.85, edgecolor="#222", lw=0.5)
    ax.set_xticks(xw)
    ax.set_xticklabels([LABELS.get(k, k) for k in w_order], rotation=32, ha="right", fontsize=6.6)
    ax.set_ylabel("Raw Cognitive Return")
    ax.set_title("c  Mean vs Worst-Case (Bottom 10%)")
    ax.legend(loc="best", fontsize=6.5)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    _save_fig(fig, "fig6_ablations_and_failures")


def main() -> None:
    _setup_style()
    p3 = json.loads((METRICS_DIR / "phase3_summary.json").read_text(encoding="utf-8"))
    bptt_rows = json.loads((METRICS_DIR / "phase3_delay_bptt.json").read_text(encoding="utf-8"))
    delay_rl = json.loads((METRICS_DIR / "phase3_delay_rl.json").read_text(encoding="utf-8"))
    cog_runs = json.loads((METRICS_DIR / "phase3_cognitive_runs.json").read_text(encoding="utf-8"))
    mot_runs = json.loads((METRICS_DIR / "phase3_motor_runs.json").read_text(encoding="utf-8"))
    p4 = json.loads((METRICS_DIR / "phase4_alignment.json").read_text(encoding="utf-8"))

    make_fig1_architecture()
    make_fig2_rliable(p3)
    make_fig3_delay_and_diagnostics(p3, bptt_rows, delay_rl, cog_runs, mot_runs)
    make_fig4_brain_alignment(p4)
    make_fig5_causal_lesions(p4)
    make_fig6_ablations_and_failures(p3, cog_runs, mot_runs)
    print("All 6 figures generated cleanly.")


if __name__ == "__main__":
    main()
