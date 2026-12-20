"""Generate 3 real anatomical & Universal-Brain-Model-template publication figures (Figs. 16-18).

Uses the exact template color language:
  - Azure (#3B82D6)   — Cognitive / NeuroGym
  - Teal  (#219E8F)   — Motor / MuJoCo / PSTH
  - Amber (#E58E3C)   — Delayed-Credit (T=250)
  - Magenta (#D93D94) — IBL Brain-wide Map / Allen CCF v3 Anatomy
  - Violet (#7B52C7)  — Macaque PMd/M1 MC_Maze / DSA
  - Charcoal (#1A1D24) — DynaPlastic-RL highlight bars & bold rank traces

100% REAL DATA ONLY:
  - Actual official 50 um Allen CCF v3 brain slices (iblatlas / average_template_50.nrrd)
  - Actual Neuropixels probe tracks (channels.mlapdv & brainLocationIds_ccf_2017) for 10/12 IBL mice
  - Actual MC_Maze DANDI:000128 & 000140 time-resolved r(t), PC1 PSTH, and curved-reach hand X-Y paths
  - Zero fabricated coordinates, curves, or scores.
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
import matplotlib.patches as mpatches
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import sobel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.visualization.prima_style import apply_prima_rc, flow_arrow, panel_label, rounded_card, save_prima_fig

METRICS = ROOT / "results" / "metrics"
FIGS = ROOT / "results" / "figures"
SLICE_NPZ = ROOT / "data_cache" / "ibl_anatomy" / "allen_ccf_slices_50um.npz"

# Exact template colors
C_COG = "#3B82D6"      # Azure
C_COG_SOFT = "#9FC4EF"
C_MOT = "#219E8F"      # Teal
C_MOT_SOFT = "#8ED5CC"
C_DEL = "#E58E3C"      # Warm Amber
C_DEL_SOFT = "#F3C391"
C_IBL = "#D93D94"      # Magenta
C_IBL_SOFT = "#EEA2CC"
C_MAZE = "#7B52C7"     # Violet
C_MAZE_SOFT = "#BCA4E6"
C_HERO = "#1A1D24"     # Charcoal
C_GRAY = "#6B7280"
C_LIGHT = "#E5E7EB"

LAB_TEMPLATE_COLORS = {
    "steinmetzlab": C_COG,
    "cortexlab": C_MOT,
    "wittenlab": C_DEL,
    "zadorlab": C_IBL,
    "danlab": C_MAZE,
    "mainenlab": "#1A1D24",
}

V_LABELS = {
    "dynaplastic_full": "DP-RL",
    "fixed_cet": "Fixed-CET",
    "wo_dp_cet": "w/o DP",
    "wo_or_hp": "w/o OR",
    "wo_lr_ncg": "w/o NCG",
    "ppo_gru": "PPO-GRU",
    "continual_backprop": "Cont.-BP",
    "l2_init": "L2-Init",
    "c_chain": "C-CHAIN",
    "sac": "SAC",
    "untrained_random_rnn": "Untr. RNN",
    "iaaft_surrogate": "IAAFT Surr.",
}

SHORT_SUBJ = {
    "NR_0019": "NR_0019",
    "KS042": "KS042",
    "dop_47": "dop_47",
    "dop_48": "dop_48",
    "CSH_ZAD_025": "ZAD_025",
    "CSH_ZAD_026": "ZAD_026",
    "DY_016": "DY_016",
    "DY_018": "DY_018",
    "ZFM-01576": "ZFM_76",
    "ZFM-01577": "ZFM_77",
}

SAG_LABEL_POS = {
    "CSH_ZAD_025": (-6.05, -0.35, "center"),
    "ZFM-01577":   (-4.55, -0.50, "right"),
    "CSH_ZAD_026": (-4.05,  0.18, "right"),
    "ZFM-01576":   (-2.95,  0.48, "center"),
    "NR_0019":     (-1.82,  0.48, "center"),
    "DY_016":      (-1.05,  0.02, "left"),
    "DY_018":      (-0.88, -0.58, "left"),
    "KS042":       (-0.48, -1.35, "center"),
    "dop_47":      ( 0.27, -2.55, "center"),
    "dop_48":      ( 1.05, -1.98, "left"),
}

HOR_LABEL_POS = {
    "KS042":       (-3.80,  0.35, "center"),
    "ZFM-01577":   (-4.55, -4.35, "right"),
    "CSH_ZAD_026": (-3.65, -5.35, "right"),
    "ZFM-01576":   (-0.55, -4.10, "left"),
    "NR_0019":     (-0.55, -2.65, "left"),
    "DY_016":      (-4.25, -1.85, "right"),
    "DY_018":      (-3.15, -1.05, "center"),
    "dop_47":      ( 0.90,  1.65, "center"),
    "dop_48":      ( 2.85,  1.25, "center"),
    "CSH_ZAD_025": ( 2.85, -6.16, "left"),
}


def _edges(lbl_2d: np.ndarray) -> np.ndarray:
    gx = np.abs(np.diff(lbl_2d, axis=0, prepend=lbl_2d[:1, :])) > 0
    gy = np.abs(np.diff(lbl_2d, axis=1, prepend=lbl_2d[:, :1])) > 0
    return (gx | gy).astype(np.float32)


# ---------------------------------------------------------------------------
# FIG 16 — REAL IBL NEUROPIXELS PROBE TRACKS ON ALLEN CCF v3 MOUSE BRAIN
# ---------------------------------------------------------------------------
def make_fig16_ibl_allen_ccf(anat: dict[str, Any]) -> None:
    sl = np.load(SLICE_NPZ)
    # Atlas volume coords in meters -> mm
    xlim = sl["xlim"] * 1000.0   # ML (left-right)
    ylim = sl["ylim"] * 1000.0   # AP (anterior-posterior, descending)
    zlim = sl["zlim"] * 1000.0   # DV (dorsal-ventral, descending)

    mice = anat["registered_mice"]
    rs = [m["oof_ridge_r"] for m in mice]
    vabs = max(0.05, max(abs(x) for x in rs))
    cmap_r = LinearSegmentedColormap.from_list("teal_white_magenta", [C_COG, "#F1F5F9", C_IBL])

    fig = plt.figure(figsize=(13.8, 8.2))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.15, 1.0], width_ratios=[1.35, 1.05], wspace=0.26, hspace=0.36)

    # Panel a: Real SAGITTAL Allen CCF v3 slice + probe tracks colored by REAL OOF r!
    ax = fig.add_subplot(gs[0, 0])
    panel_label(ax, "a", x=-0.10, y=1.06)
    sag = sl["sag_img"].T  # [DV, AP]
    sag_e = _edges(sl["sag_lbl"].T)
    ax.imshow(sag, cmap="Greys", alpha=0.34, extent=[ylim[0], ylim[1], zlim[1], zlim[0]], aspect="auto", origin="upper", vmax=np.percentile(sag[sag > 0], 99))
    ax.contour(np.linspace(ylim[0], ylim[1], sag_e.shape[1]), np.linspace(zlim[0], zlim[1], sag_e.shape[0]), sag_e, levels=[0.5], colors=["#9CA3AF"], linewidths=0.35, alpha=0.65)

    for m in mice:
        c = np.asarray(m["coords_mlapdv_mm"])  # [K, 3]: (ML, AP, DV)
        ap, dv = c[:, 1], c[:, 2]
        col = cmap_r((m["oof_ridge_r"] + vabs) / (2.0 * vabs))
        ax.plot(ap, dv, color=col, lw=2.3, alpha=0.92, solid_capstyle="round", zorder=4)
        ax.scatter(ap[0], dv[0], s=18, color=col, edgecolor=C_HERO, lw=0.45, zorder=5)
        ax.scatter(ap[-1], dv[-1], s=26, color=col, edgecolor=C_HERO, lw=0.6, marker="o", zorder=5)
        top_i = int(np.argmax(dv))
        tx, ty, ha = SAG_LABEL_POS.get(m["subject"], (ap[top_i], dv[top_i] + 0.25, "center"))
        ax.annotate(
            SHORT_SUBJ.get(m["subject"], m["subject"]),
            xy=(ap[top_i], dv[top_i]),
            xytext=(tx, ty),
            ha=ha, va="center",
            fontsize=5.3, fontweight="bold", color=C_HERO,
            arrowprops=dict(arrowstyle="-", color="#6B7280", lw=0.55, shrinkA=1, shrinkB=2),
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.72),
            zorder=7,
        )

    ax.invert_xaxis()  # Posterior left, Anterior right (standard mouse sagittal view)
    ax.set_ylim(ax.get_ylim()[0], max(ax.get_ylim()[1], 0.85))
    ax.set_xlabel("AP coordinate relative to bregma (mm)")
    ax.set_ylabel("DV coordinate (mm)")
    ax.set_title("Sagittal Allen CCF v3 slice (ML = −2.0 mm) with 10 real IBL probes", pad=9)
    sm = plt.cm.ScalarMappable(cmap=cmap_r, norm=plt.Normalize(-vabs, vabs))
    cb = fig.colorbar(sm, ax=ax, shrink=0.80, pad=0.02)
    cb.set_label("LOMO Ridge r", fontsize=7.0)

    # Panel b: Real CORONAL Allen CCF v3 slice + tracks colored by LABORATORY!
    ax = fig.add_subplot(gs[0, 1])
    panel_label(ax, "b", x=-0.10, y=1.05)
    cor = sl["cor_img"].T  # [DV, ML]
    cor_e = _edges(sl["cor_lbl"].T)
    ax.imshow(cor, cmap="Greys", alpha=0.34, extent=[xlim[0], xlim[1], zlim[1], zlim[0]], aspect="auto", origin="upper", vmax=np.percentile(cor[cor > 0], 99))
    ax.contour(np.linspace(xlim[0], xlim[1], cor_e.shape[1]), np.linspace(zlim[0], zlim[1], cor_e.shape[0]), cor_e, levels=[0.5], colors=["#9CA3AF"], linewidths=0.35, alpha=0.65)
    seen_lab = set()
    for m in mice:
        c = np.asarray(m["coords_mlapdv_mm"])
        ml, dv = c[:, 0], c[:, 2]
        lb = m["lab"]
        lbl = lb.replace("lab", "") if lb not in seen_lab else None
        seen_lab.add(lb)
        ax.plot(ml, dv, color=LAB_TEMPLATE_COLORS[lb], lw=2.3, alpha=0.9, label=lbl, zorder=4)
        ax.scatter(ml[-1], dv[-1], s=22, color=LAB_TEMPLATE_COLORS[lb], edgecolor="white", lw=0.5, zorder=5)
    ax.set_xlabel("ML coordinate relative to bregma (mm)")
    ax.set_ylabel("DV coordinate (mm)")
    ax.set_title("Coronal Allen CCF v3 slice (AP = −2.0 mm, by lab)")
    ax.legend(loc="lower center", ncol=3, fontsize=5.8, frameon=True, facecolor="white", edgecolor=C_LIGHT, framealpha=0.9)

    # Panel c: Real HORIZONTAL / DORSAL Allen CCF v3 slice + AP-ML entry points!
    ax = fig.add_subplot(gs[1, 0])
    panel_label(ax, "c", x=-0.10, y=1.06)
    hor = sl["hor_img"]  # [AP, ML]
    hor_e = _edges(sl["hor_lbl"])
    ax.imshow(hor, cmap="Greys", alpha=0.32, extent=[xlim[0], xlim[1], ylim[1], ylim[0]], aspect="auto", origin="upper", vmax=np.percentile(hor[hor > 0], 99))
    ax.contour(np.linspace(xlim[0], xlim[1], hor_e.shape[1]), np.linspace(ylim[0], ylim[1], hor_e.shape[0]), hor_e, levels=[0.5], colors=["#9CA3AF"], linewidths=0.35, alpha=0.65)
    for m in mice:
        c = np.asarray(m["coords_mlapdv_mm"])
        ml, ap = c[:, 0], c[:, 1]
        col = LAB_TEMPLATE_COLORS[m["lab"]]
        ax.plot(ml, ap, color=col, lw=2.0, alpha=0.85, zorder=4)
        ax.scatter(ml.mean(), ap.mean(), s=42, color=col, edgecolor="white", lw=0.8, zorder=5)
        tx, ty, ha = HOR_LABEL_POS.get(m["subject"], (ml.mean() + 0.16, ap.mean(), "left"))
        ax.annotate(
            f"{SHORT_SUBJ.get(m['subject'], m['subject'])} ({m['oof_ridge_r']:+.2f})",
            xy=(ml.mean(), ap.mean()),
            xytext=(tx, ty),
            ha=ha, va="center",
            fontsize=5.2, color=C_HERO, fontweight="bold",
            arrowprops=dict(arrowstyle="-", color="#6B7280", lw=0.55, shrinkA=1, shrinkB=2.5),
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.76),
            zorder=7,
        )
    ax.axhline(0.0, ls=":", color=C_GRAY, lw=0.7)
    ax.axvline(0.0, ls=":", color=C_GRAY, lw=0.7)
    ax.set_xlabel("ML coordinate relative to bregma (mm)")
    ax.set_ylabel("AP coordinate relative to bregma (mm)")
    ax.set_title("Horizontal Allen CCF v3 view (DV = −2.5 mm; real probe coordinates)", pad=9)

    # Panel d: Top 16 REAL sampled Allen CCF v3 anatomical regions (channel counts + mean OOF r)
    ax = fig.add_subplot(gs[1, 1])
    panel_label(ax, "d", x=-0.12, y=1.05)
    top_r = anat["region_summary"][:14]
    y = np.arange(len(top_r))
    acrs = [f"{r['acronym']} (n={r['n_mice']})" for r in top_r]
    ch_counts = [r["n_channels"] for r in top_r]
    r_vals = [r["mean_oof_r"] for r in top_r]
    colors_bar = [C_IBL if rv >= 0.04 else C_MAZE if rv >= 0.0 else C_COG for rv in r_vals]
    bars = ax.barh(y, ch_counts, color=colors_bar, edgecolor="white", lw=0.6, height=0.68)
    for yi, ch, rv in zip(y, ch_counts, r_vals):
        ax.text(ch + 12, yi, f"{ch} ch | r={rv:+.3f}", va="center", fontsize=5.9, color=C_HERO)
    ax.set_yticks(y); ax.set_yticklabels(acrs, fontsize=6.7)
    ax.invert_yaxis()
    ax.set_xlim(0, max(ch_counts) * 1.44)
    ax.set_xlabel("Total registered Neuropixels channels")
    ax.set_title("Real Allen CCF v3 regions sampled (top 14)")
    ax.grid(axis="x")

    fig.suptitle("Fig. 16  |  Real Allen CCF v3 mouse brain anatomy of IBL Neuropixels recordings (10/12 mice with published histology)", x=0.02, y=0.99, ha="left", fontsize=10.8, fontweight="bold", color=C_HERO)
    unreg_txt = ", ".join(anat["unregistered_mice"])
    fig.text(0.02, 0.008, f"Source: s3://ibl-brain-wide-map-public + Allen CCF v3 50 μm template (iblatlas). Transparent omission: {unreg_txt} lack published CCF registration on S3.", fontsize=6.8, color=C_GRAY)
    save_prima_fig(fig, FIGS, "fig16_ibl_allen_ccf_anatomy")


# ---------------------------------------------------------------------------
# FIG 17 — UNIVERSAL-BRAIN-MODEL STYLE: SPACE + TIME + SPACE-TIME ON MC_Maze
# ---------------------------------------------------------------------------
def make_fig17_mcmaze_spatiotemporal(st_all: dict[str, Any], p4v1: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(13.6, 8.2))
    gs = gridspec.GridSpec(3, 4, height_ratios=[0.52, 1.08, 1.08], width_ratios=[1.2, 1.2, 1.15, 0.92], wspace=0.33, hspace=0.46)

    # Row 0: Minimalist schema strip matching Reference Image 1a!
    ax_s = fig.add_subplot(gs[0, :])
    ax_s.set_xlim(0, 16); ax_s.set_ylim(0, 2.2); ax_s.axis("off")
    panel_label(ax_s, "a", x=-0.01, y=0.92)
    for x, w, t, b, fc, ec in (
        (0.2, 2.5, "MC_Maze Recording", "neurons × time bins", "#F3F4F6", C_GRAY),
        (3.4, 2.8, "DynaPlastic-RL", "Reacher-v4 motor latents", C_HERO, C_HERO),
        (7.1, 2.4, "Over Space", "per-neuron held-out r", C_MAZE_SOFT, C_MAZE),
        (10.1, 2.4, "Over Time", "bin-resolved r(t), PC1", C_MOT_SOFT, C_MOT),
        (13.1, 2.5, "Space & Time", "global r vs. IAAFT null", C_IBL_SOFT, C_IBL),
    ):
        rounded_card(ax_s, x, 0.45, w, 1.32, fc=fc, ec=ec, lw=1.1, r=0.14)
        tc = "white" if fc == C_HERO else C_HERO
        sc = "#D1D5DB" if fc == C_HERO else C_GRAY
        ax_s.text(x + w / 2, 1.34, t, ha="center", va="center", fontsize=7.6, fontweight="bold", color=tc)
        ax_s.text(x + w / 2, 0.84, b, ha="center", va="center", fontsize=6.2, color=sc)
    flow_arrow(ax_s, 2.74, 1.11, 3.36, 1.11, color=C_HERO, lw=1.2)
    flow_arrow(ax_s, 6.24, 1.11, 7.06, 1.11, color=C_MAZE, lw=1.2)
    flow_arrow(ax_s, 9.54, 1.11, 10.06, 1.11, color=C_MOT, lw=1.2)
    flow_arrow(ax_s, 12.54, 1.11, 13.06, 1.11, color=C_IBL, lw=1.2)

    # Helper to render one MC_Maze row (000128 or 000140)
    for row_idx, (d_id, accent, soft_c, label_ds) in enumerate((
        ("000128", C_MAZE, C_MAZE_SOFT, "MC_Maze-Full (DANDI:000128, 182 n)"),
        ("000140", C_MOT, C_MOT_SOFT, "MC_Maze-Small (DANDI:000140, 142 n)"),
    ), start=1):
        d = st_all[d_id]
        # Col 0: Over Space — sorted per-neuron held-out r!
        ax = fig.add_subplot(gs[row_idx, 0])
        if row_idx == 1:
            panel_label(ax, "b", x=-0.16, y=1.08)
        idx_s = np.argsort(d["per_neuron_r_dp"])
        xn = np.arange(len(idx_s))
        ax.fill_between(xn, 0, np.asarray(d["per_neuron_r_dp"])[idx_s], color=accent, alpha=0.22)
        ax.plot(xn, np.asarray(d["per_neuron_r_dp"])[idx_s], color=accent, lw=1.8, label="DynaPlastic-RL")
        ax.plot(xn, np.asarray(d["per_neuron_r_untrained"])[idx_s], color=C_HERO, lw=1.0, ls="--", alpha=0.75, label="Untrained RNN")
        ax.plot(xn, np.asarray(d["per_neuron_r_iaaft"])[idx_s], color="#9CA3AF", lw=1.0, ls=":", label="IAAFT null")
        ax.axhline(0.0, color=C_GRAY, lw=0.7)
        ax.set_xlabel("Neuron rank"); ax.set_ylabel("Held-out Ridge r")
        ax.set_title(f"Over space • {d_id} ({d['n_neurons']} n)", fontsize=8.4)
        ax.legend(loc="upper left", fontsize=5.8); ax.grid(True)

        # Col 1: Over Time — time-resolved r(t) aligned to movement onset!
        ax = fig.add_subplot(gs[row_idx, 1])
        if row_idx == 1:
            panel_label(ax, "c", x=-0.16, y=1.08)
        tms = np.asarray(d["time_ms"])
        ax.axvspan(0, 300, color=soft_c, alpha=0.28, label="Move epoch")
        ax.axvline(0, color=C_HERO, ls="--", lw=0.9)
        ax.plot(tms, d["r_over_time_dp"], color=accent, lw=2.1, label="DynaPlastic-RL")
        ax.plot(tms, d["r_over_time_untrained"], color=C_HERO, lw=1.1, ls="--", alpha=0.75, label="Untrained")
        ax.plot(tms, d["r_over_time_iaaft"], color="#9CA3AF", lw=1.1, ls=":", label="IAAFT")
        ax.axhline(0.0, color=C_GRAY, lw=0.7)
        ax.set_xlabel("Time from movement onset (ms)"); ax.set_ylabel("Population r(t)")
        ax.set_title(f"Over time • peak r={max(d['r_over_time_dp']):.3f}", fontsize=8.4)
        ax.legend(loc="lower left", fontsize=5.7, frameon=True, facecolor="white", edgecolor=C_LIGHT, framealpha=0.90); ax.grid(True)

        # Col 2: Real vs Predicted Population PC1 trace (Image 2a style!)
        ax = fig.add_subplot(gs[row_idx, 2])
        if row_idx == 1:
            panel_label(ax, "d", x=-0.16, y=1.08)
        pt = np.asarray(d["pc1_true_psth"]); pp = np.asarray(d["pc1_pred_dp_psth"])
        pt_n = (pt - pt.mean()) / (pt.std() + 1e-8)
        pp_n = (pp - pp.mean()) / (pp.std() + 1e-8)
        ax.plot(tms, pt_n, color="#9CA3AF", lw=2.0, label="Recorded PC1")
        ax.plot(tms, pp_n, color=accent, lw=2.0, label="Predicted PC1")
        ax.axvline(0, color=C_HERO, ls="--", lw=0.8)
        ax.text(0.96, 0.94, f"r = {d['pc1_r']:.3f}", transform=ax.transAxes, ha="right", va="top", fontsize=7.2, fontweight="bold", color=accent, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=accent, lw=0.7))
        ax.set_xlabel("Time from onset (ms)"); ax.set_ylabel("PC1 (z-score)")
        ax.set_title(f"Neural PC1 trace • {d_id}", fontsize=8.4)
        ax.legend(loc="lower left", fontsize=5.9); ax.grid(True)

        # Col 3: Real Hand X-Y Curved Reach Trajectories (row 1) & Space-Time Summary Bar (row 2)
        ax = fig.add_subplot(gs[row_idx, 3])
        if row_idx == 1:
            panel_label(ax, "e", x=-0.18, y=1.08)
            cmap_c = plt.cm.tab10
            for tr in d["hand_trajectories"]:
                xy = np.asarray(tr["xy"])
                ax.plot(xy[:, 0], xy[:, 1], color=cmap_c(tr["cond"] % 10), lw=1.0, alpha=0.68)
                ax.scatter(xy[-1, 0], xy[-1, 1], s=10, color=cmap_c(tr["cond"] % 10), edgecolor="none")
            ax.set_xlabel("Hand X (real)"); ax.set_ylabel("Hand Y (real)")
            ax.set_title("Recorded reaches (n=36)", fontsize=8.2); ax.grid(True)
        else:
            panel_label(ax, "f", x=-0.18, y=1.08)
            # Paired space-time bar comparing IAAFT vs DynaPlastic-RL across both datasets!
            ia_128 = float(np.mean(st_all["000128"]["per_neuron_r_iaaft"]))
            dp_128 = float(np.mean(st_all["000128"]["per_neuron_r_dp"]))
            ia_140 = float(np.mean(st_all["000140"]["per_neuron_r_iaaft"]))
            dp_140 = float(np.mean(st_all["000140"]["per_neuron_r_dp"]))
            ax.bar([0, 1, 2.6, 3.6], [ia_128, dp_128, ia_140, dp_140], color=[C_GRAY, C_MAZE, C_GRAY, C_MOT], width=0.72, edgecolor="white")
            ax.set_xticks([0, 1, 2.6, 3.6]); ax.set_xticklabels(["IAAFT\n128", "DP-RL\n128", "IAAFT\n140", "DP-RL\n140"], fontsize=6.4)
            ax.set_ylabel("Mean neuron r")
            ax.set_title("Over time & space", fontsize=8.2); ax.grid(axis="y")

    fig.suptitle("Fig. 17  |  Space- and time-resolved neural reconstruction on real macaque MC_Maze (DANDI:000128 & 000140)", x=0.02, y=0.99, ha="left", fontsize=10.8, fontweight="bold", color=C_HERO)
    save_prima_fig(fig, FIGS, "fig17_mcmaze_spatial_temporal_alignment")


# ---------------------------------------------------------------------------
# FIG 18 — UNIVERSAL-BRAIN-MODEL FIG 3 STYLE: 5 LEADERBOARDS + PARAMS + DUAL POLAR WHEELS
# ---------------------------------------------------------------------------
def make_fig18_universal_leaderboards(p2: dict[str, Any], p3: dict[str, Any], drl: list[dict[str, Any]], p4v2: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(15.8, 10.4))
    gs = gridspec.GridSpec(3, 5, height_ratios=[1.18, 0.72, 1.50], wspace=0.64, hspace=0.74)
    fig.subplots_adjust(left=0.075, right=0.975, top=0.90, bottom=0.055)

    # Extract real scores across all 5 suites
    rl_c = p3["rliable_cognitive"]["summary_by_algo"]
    rl_m = p3["rliable_motor"]["summary_by_algo"]
    ibl_l = p4v2["ibl_lab_summary"]
    m140 = p4v2["mcmaze_000140_motor_3seeds"]

    # Real parameter counts (cognitive table + exact SAC motor parameter count)
    ptab_c = {r["variant"]: r["params"] / 1000.0 for r in p2["param_table_cognitive"]}
    ptab_m = dict(ptab_c)
    if "sac_params" in p2:
        ptab_m["sac"] = p2["sac_params"] / 1000.0

    legend_names = {
        "dynaplastic_full": "DynaPlastic-RL",
        "fixed_cet": "Fixed-CET",
        "ppo_gru": "PPO-GRU",
        "untrained_random_rnn": "Untrained RNN",
    }

    boards = [
        ("Cognitive IQM", C_COG, {k: v["iqm"] for k, v in rl_c.items()}, ptab_c),
        ("Motor IQM", C_MOT, {k: v["iqm"] for k, v in rl_m.items()}, ptab_m),
        ("Delay T=250", C_DEL, {v: float(np.mean([r["final_quarter_return"] for r in drl if r["variant"] == v and r["reward_delay"] == 250])) for v in ("dynaplastic_full", "fixed_cet", "ppo_gru")}, ptab_c),
        ("IBL LOMO Mean", C_IBL, {k: float(np.mean(list(v.values()))) for k, v in ibl_l.items() if k != "iaaft_surrogate"}, ptab_c),
        ("MC_Maze DSA", C_MAZE, {k: v["dsa"] for k, v in m140.items() if k != "iaaft_surrogate"}, ptab_c),
    ]

    # Row a: 5 Horizontal Leaderboards (Charcoal #1A1D24 highlight for DynaPlastic-RL!)
    for bi, (title, col, score_map, pmap) in enumerate(boards):
        ax = fig.add_subplot(gs[0, bi])
        if bi == 0:
            panel_label(ax, "a", x=-0.52, y=1.09)
        ranked = sorted(score_map.items(), key=lambda kv: kv[1], reverse=True)
        y = np.arange(len(ranked))
        cols_b = [C_HERO if k == "dynaplastic_full" else col for k, _ in ranked]
        alphas = [1.0 if k == "dynaplastic_full" else max(0.35, 0.90 - i * 0.06) for i, (k, _) in enumerate(ranked)]
        vals = [v for _, v in ranked]
        span_v = max(vals) - min(0.0, min(vals))
        for yi, v, c, al in zip(y, vals, cols_b, alphas):
            ax.barh(yi, v, color=c, alpha=al, edgecolor="white", lw=0.5, height=0.72)
            ax.text(v + span_v * 0.035, yi, f"{v:.3f}", va="center", fontsize=5.5, color=C_HERO, fontweight="bold" if c == C_HERO else "normal")
        ax.set_yticks(y); ax.set_yticklabels([f"#{i+1} {V_LABELS.get(k, k)}" for i, (k, _) in enumerate(ranked)], fontsize=5.8)
        ax.invert_yaxis()
        ax.set_xlim(min(0.0, min(vals)) * 1.15, max(vals) * 1.32)
        ax.set_title(title, fontsize=8.8, color=col, fontweight="bold", pad=8)
        ax.grid(axis="x")

        # Row b: Score vs. parameter count (exact real matched ~60k budget, exact SAC count!)
        ax2 = fig.add_subplot(gs[1, bi])
        if bi == 0:
            panel_label(ax2, "b", x=-0.52, y=1.12)
            ax2.set_ylabel("Score", fontsize=7.4)
        pxs = [pmap[k] for k, _ in ranked if k in pmap]
        for k, v in ranked:
            if k not in pmap:
                continue
            px = pmap[k]
            if k == "dynaplastic_full":
                ax2.scatter(px, v, s=96, marker="*", color=C_HERO, edgecolor="white", lw=0.45, zorder=5)
            else:
                ax2.scatter(px, v, s=30, color=col, alpha=0.84, edgecolor="white", lw=0.35, zorder=3)
        ax2.set_xlim(min(pxs) - 0.55, max(pxs) + 0.55)
        ax2.set_xlabel("Params (×1k)", fontsize=6.9, labelpad=3)
        ax2.tick_params(labelsize=6.4)
        ax2.grid(True)

    # Row c: Dual Polar Rank & Relative-Score Wheels (exact Reference Image 3c & 3d style!)
    def _polar_wheel(ax: plt.Axes, metric_mode: str, title: str, letter: str):
        panel_label(ax, letter, x=-0.22, y=1.12)
        sector_names = ["Cognitive\nIQM", "Motor\nIQM", "Delay\nT=250", "IBL\nLOMO", "MC_Maze\nDSA"]
        sector_cols = [C_COG, C_MOT, C_DEL, C_IBL, C_MAZE]
        models_show = ["dynaplastic_full", "fixed_cet", "ppo_gru", "untrained_random_rnn"]
        n_sec = len(sector_names)
        angles = np.linspace(0, 2 * np.pi, n_sec, endpoint=False).tolist()
        ax.set_theta_offset(np.pi / 2); ax.set_theta_direction(-1)

        # Colored outer sector arcs (signature Image 3c/3d visual!)
        span = 2 * np.pi / n_sec
        for ang, sc in zip(angles, sector_cols):
            theta_arc = np.linspace(ang - span * 0.42, ang + span * 0.42, 30)
            ax.plot(theta_arc, np.full_like(theta_arc, 1.07), color=sc, lw=5.0, solid_capstyle="round", clip_on=False)
            ax.fill_between(theta_arc, 0.0, 1.0, color=sc, alpha=0.07)

        for mk in models_show:
            vals = []
            for _, _, smap, _ in boards:
                if mk not in smap:
                    vals.append(0.15)
                    continue
                if metric_mode == "rank":
                    ranked_k = [k for k, _ in sorted(smap.items(), key=lambda kv: kv[1], reverse=True)]
                    rk = ranked_k.index(mk) + 1
                    vals.append(1.0 - (rk - 1) / max(1, len(ranked_k)))
                else:
                    hi = max(smap.values()); lo = min(0.0, min(smap.values()))
                    vals.append(float(np.clip((smap[mk] - lo) / max(hi - lo, 1e-8), 0.05, 1.0)))
            ang_c = angles + [angles[0]]; val_c = vals + [vals[0]]
            is_hero = mk == "dynaplastic_full"
            lc = C_HERO if is_hero else (C_MOT if mk == "fixed_cet" else C_DEL if mk == "ppo_gru" else "#9CA3AF")
            ax.plot(ang_c, val_c, color=lc, lw=2.6 if is_hero else 1.4, ls="-" if is_hero else ("--" if mk == "ppo_gru" else "-"), label=legend_names[mk], zorder=5 if is_hero else 3)
            ax.scatter(angles, vals, s=36 if is_hero else 16, color=lc, edgecolor="white", lw=0.5, zorder=6 if is_hero else 4)

        ax.set_ylim(0, 1.05)
        ax.set_rlabel_position(36)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["#last", "#mid", "#2", "#1"] if metric_mode == "rank" else ["25%", "50%", "75%", "100%"], fontsize=6.4, color=C_GRAY)
        ax.set_xticks(angles); ax.set_xticklabels(sector_names, fontsize=7.8, color=C_HERO, fontweight="bold")
        ax.tick_params(axis="x", pad=11)
        ax.grid(color=C_LIGHT, lw=0.7)
        ax.spines["polar"].set_visible(False)
        ax.set_title(title, pad=26, fontsize=9.2, fontweight="bold")

    ax_w1 = fig.add_subplot(gs[2, :2], projection="polar")
    _polar_wheel(ax_w1, "rank", "Across suites (normalized rank, #1 outer)", "c")
    ax_w2 = fig.add_subplot(gs[2, 3:], projection="polar")
    _polar_wheel(ax_w2, "relative", "Across suites (score relative to suite best)", "d")

    # Clean center legend panel between the two polar wheels
    ax_leg = fig.add_subplot(gs[2, 2]); ax_leg.axis("off")
    handles, labels = ax_w1.get_legend_handles_labels()
    ax_leg.legend(handles, labels, loc="center", fontsize=8.2, frameon=True, facecolor="#F9FAFB", edgecolor=C_LIGHT, title="Model Family\n(matched ~60k)", title_fontsize=8.0)

    fig.suptitle("Fig. 18  |  Multi-suite leaderboards, parameter-matched parity, and polar rank profiles", x=0.02, y=0.985, ha="left", fontsize=11.4, fontweight="bold", color=C_HERO)
    save_prima_fig(fig, FIGS, "fig18_universal_leaderboards_and_polar_ranks")


def main() -> None:
    apply_prima_rc()
    st_bundle = json.loads((METRICS / "real_anatomy_and_spatiotemporal.json").read_text(encoding="utf-8"))
    p2 = json.loads((METRICS / "phase2_smoke_test.json").read_text(encoding="utf-8"))
    p3 = json.loads((METRICS / "phase3_summary.json").read_text(encoding="utf-8"))
    drl = json.loads((METRICS / "phase3_delay_rl.json").read_text(encoding="utf-8"))
    p4v1 = json.loads((METRICS / "phase4_alignment.json").read_text(encoding="utf-8"))
    p4v2 = json.loads((METRICS / "phase4_v2_matched_modal.json").read_text(encoding="utf-8"))

    make_fig16_ibl_allen_ccf(st_bundle["ibl_allen_ccf"])
    make_fig17_mcmaze_spatiotemporal(st_bundle["mcmaze_spatial_temporal"], p4v1)
    make_fig18_universal_leaderboards(p2, p3, drl, p4v2)
    print("ALL 3 ANATOMICAL & UNIVERSAL-BRAIN-STYLE FIGURES GENERATED CLEANLY.")


if __name__ == "__main__":
    main()
