"""Modern 2026 scientific publication figure design system (DeepMind / Nature style).

Fresh, cohesive, colorblind-safe palette with generous whitespace, soft tinted surfaces,
crisp geometric vectors, and refined Obsidian Slate typography:
  - Electric Indigo (#4F46E5) — primary proposed method (DynaPlastic-RL)
  - Ocean Cyan      (#0891B2) — secondary strong comparator (Fixed-CET)
  - Emerald         (#059669) — positive / homeostatic / Softplus Smooth-Leaky
  - Amber Gold      (#D97706) — PPO-GRU / timing / warning highlights
  - Violet          (#7C3AED) — neuromodulatory context (LR-NCG)
  - Coral Rose      (#E11D48) — focal highlights / failures / Continual-BP / LEACE drop
  - Obsidian Slate  (#1E293B) — primary text & axes
  - Cool Steel      (#64748B) — secondary labels & neutral baselines
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# Modern 2026 Scientific Palette
INDIGO = "#4F46E5"
INDIGO_DARK = "#312E81"
INDIGO_SOFT = "#EEF2FF"
CYAN = "#0891B2"
CYAN_BRIGHT = "#06B6D4"
CYAN_SOFT = "#ECFEFF"
EMERALD = "#059669"
EMERALD_SOFT = "#ECFDF5"
AMBER = "#D97706"
AMBER_SOFT = "#FFFBEB"
VIOLET = "#7C3AED"
VIOLET_SOFT = "#F5F3FF"
CORAL = "#E11D48"
CORAL_SOFT = "#FFF1F2"
SKY = "#3B82F6"
TEAL_MINT = "#14B8A6"
SLATE_DARK = "#0F172A"
SLATE_TEXT = "#1E293B"
SLATE_MID = "#475569"
SLATE_MUTED = "#64748B"
BORDER_LIGHT = "#CBD5E1"
GRID_COLOR = "#E2E8F0"
CARD_BG = "#F8FAFC"

# Semantic aliases
NAVY = INDIGO
TEAL = CYAN_BRIGHT
TEAL_DARK = CYAN
SAGE = EMERALD
LAVENDER = VIOLET
ORANGE = AMBER
CRIMSON = CORAL
GRAY_DARK = SLATE_TEXT
GRAY_MID = SLATE_MUTED
GRAY_LIGHT = BORDER_LIGHT
GRAY_CARD = CARD_BG

VARIANT_COLORS = {
    "dynaplastic_full": INDIGO,
    "fixed_cet": CYAN,
    "wo_dp_cet": SKY,
    "wo_or_hp": EMERALD,
    "wo_lr_ncg": VIOLET,
    "ppo_gru": AMBER,
    "continual_backprop": CORAL,
    "l2_init": "#94A3B8",
    "c_chain": "#CA8A04",
    "sac": TEAL_MINT,
    "untrained_random_rnn": "#334155",
    "iaaft_surrogate": "#CBD5E1",
}

VARIANT_LABELS = {
    "dynaplastic_full": "DynaPlastic-RL",
    "fixed_cet": "Fixed-CET",
    "wo_dp_cet": "w/o DP-CET",
    "wo_or_hp": "w/o OR-HP",
    "wo_lr_ncg": "w/o LR-NCG",
    "ppo_gru": "PPO-GRU",
    "continual_backprop": "Continual-BP",
    "l2_init": "L2-Init",
    "c_chain": "C-CHAIN",
    "sac": "SAC",
    "untrained_random_rnn": "Untrained RNN",
    "iaaft_surrogate": "IAAFT Surr.",
}

LAB_COLORS = {
    "steinmetzlab": INDIGO,
    "cortexlab": CYAN,
    "wittenlab": EMERALD,
    "zadorlab": AMBER,
    "danlab": VIOLET,
    "mainenlab": CORAL,
}


def apply_prima_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.2,
            "axes.titlesize": 9.4,
            "axes.titleweight": "bold",
            "axes.titlecolor": SLATE_DARK,
            "axes.labelsize": 8.2,
            "axes.labelcolor": SLATE_TEXT,
            "axes.edgecolor": "#64748B",
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": SLATE_MID,
            "ytick.color": SLATE_MID,
            "xtick.labelsize": 7.3,
            "ytick.labelsize": 7.3,
            "legend.fontsize": 7.1,
            "legend.frameon": False,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.65,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
        }
    )


def panel_label(ax: plt.Axes, letter: str, x: float = -0.13, y: float = 1.06, fontsize: float = 12.0) -> None:
    ax.text(
        x, y, letter,
        transform=ax.transAxes,
        fontsize=fontsize,
        fontweight="bold",
        color=SLATE_DARK,
        va="bottom",
        ha="left",
    )


def rounded_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str = CARD_BG,
    ec: str = BORDER_LIGHT,
    lw: float = 1.0,
    r: float = 0.14,
    zorder: int = 2,
    alpha: float = 1.0,
    ls: str = "-",
) -> mpatches.FancyBboxPatch:
    p = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder, alpha=alpha,
    )
    ax.add_patch(p)
    return p


def pill_badge(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    fc: str = INDIGO,
    tc: str = "white",
    w: float = 1.3,
    h: float = 0.38,
    fontsize: float = 5.8,
) -> None:
    rounded_card(ax, x - w / 2, y - h / 2, w, h, fc=fc, ec="none", lw=0, r=h / 2, zorder=6)
    ax.text(x, y, text, ha="center", va="center", color=tc, fontsize=fontsize, fontweight="bold", zorder=7)


def trapezoid(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h_left: float,
    h_right: float,
    fc: str = EMERALD,
    ec: str = "#047857",
    lw: float = 1.0,
    label: str = "",
    text_color: str = "white",
    fontsize: float = 6.8,
) -> None:
    verts = [
        (x, y - h_left / 2),
        (x + w, y - h_right / 2),
        (x + w, y + h_right / 2),
        (x, y + h_left / 2),
    ]
    poly = mpatches.Polygon(verts, closed=True, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3)
    ax.add_patch(poly)
    if label:
        ax.text(x + w / 2, y, label, ha="center", va="center", color=text_color, fontsize=fontsize, fontweight="bold", zorder=4)


def stacked_slices(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    n: int = 4,
    dx: float = 0.10,
    dy: float = 0.08,
    fc: str = INDIGO_SOFT,
    ec: str = INDIGO,
) -> None:
    for i in range(n - 1, -1, -1):
        rect = mpatches.FancyBboxPatch(
            (x + i * dx, y + i * dy), w, h,
            boxstyle="round,pad=0.01,rounding_size=0.06",
            facecolor=fc if i > 0 else "#FFFFFF",
            edgecolor=ec, linewidth=0.9, zorder=2 + (n - i) * 0.1,
        )
        ax.add_patch(rect)


def flow_arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: str = SLATE_MID,
    lw: float = 1.25,
    ls: str = "-",
    rad: float = 0.0,
    head: str = "-|>",
    mutation_scale: float = 10,
) -> None:
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle=head,
            color=color,
            lw=lw,
            linestyle=ls,
            shrinkA=0,
            shrinkB=0,
            mutation_scale=mutation_scale,
            connectionstyle=f"arc3,rad={rad}",
        ),
        zorder=5,
    )


def draw_radar_chart(
    ax: plt.Axes,
    categories: Sequence[str],
    series: Sequence[tuple[str, Sequence[float], str, str]],
    r_min: float = 0.0,
    r_max: float = 1.0,
    tick_vals: Sequence[float] = (0.2, 0.4, 0.6, 0.8, 1.0),
) -> None:
    n = len(categories)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(r_min, r_max)
    ax.set_yticks(list(tick_vals))
    ax.set_yticklabels([f"{t:.1f}" for t in tick_vals], fontsize=6.6, color=SLATE_MUTED)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(list(categories), fontsize=7.6, color=SLATE_TEXT)
    ax.grid(color=GRID_COLOR, linewidth=0.8)
    ax.spines["polar"].set_color(BORDER_LIGHT)
    ax.spines["polar"].set_linewidth(1.0)

    for label, vals, color, ls in series:
        v = list(vals) + [vals[0]]
        ax.plot(angles, v, color=color, linewidth=2.1, linestyle=ls, label=label, zorder=3)
        ax.fill(angles, v, color=color, alpha=0.17 if ls == "-" else 0.07, zorder=2)
        ax.scatter(angles[:-1], list(vals), s=22, color=color, edgecolor="white", linewidth=0.6, zorder=4)


def save_prima_fig(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / f"{stem}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {stem}.pdf / .png", flush=True)
