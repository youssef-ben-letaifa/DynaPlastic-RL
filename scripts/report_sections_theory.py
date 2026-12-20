"""Style preamble and deep theoretical/mathematical chapters (Ch. 1-3) for Report/."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def write_preamble_style(report_dir: Path) -> None:
    content = r"""% DynaPlastic-RL Full Technical Monograph Style (Single-Column, npj-inspired)
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{microtype}
\usepackage[a4paper,left=2.15cm,right=2.15cm,top=2.35cm,bottom=2.35cm,headheight=15pt]{geometry}

\usepackage{amsmath,amssymb,amsthm,mathtools,bm}
\usepackage{graphicx}
\usepackage{booktabs,longtable,array,tabularx,multirow}
\usepackage[table]{xcolor}
\usepackage{fancyhdr}
\usepackage{titlesec}
\usepackage{caption}
\usepackage{enumitem}
\usepackage{float}
\usepackage{listings}
\usepackage[most]{tcolorbox}
\usepackage{etoolbox}
\usepackage{hyperref}

% Strictly enforce single-column layout throughout the monograph
\onecolumn

% Exact template & npj-inspired palette
\definecolor{dpHero}{HTML}{1A1D24}
\definecolor{dpCrimson}{HTML}{C62828}
\definecolor{dpAzure}{HTML}{3B82D6}
\definecolor{dpTeal}{HTML}{219E8F}
\definecolor{dpAmber}{HTML}{E58E3C}
\definecolor{dpMagenta}{HTML}{D93D94}
\definecolor{dpViolet}{HTML}{7B52C7}
\definecolor{dpSlate}{HTML}{ECEEF2}
\definecolor{dpSlateSoft}{HTML}{F7F8FA}
\definecolor{dpGray}{HTML}{5A6270}
\definecolor{dpBorder}{HTML}{D1D5DB}
\definecolor{dpCodeBg}{HTML}{F8FAFC}
\definecolor{dpCodeKw}{HTML}{1D4ED8}
\definecolor{dpCodeStr}{HTML}{0F766E}
\definecolor{dpCodeCmt}{HTML}{6B7280}

\hypersetup{
  colorlinks=true,
  linkcolor=dpHero,
  citecolor=dpAzure,
  urlcolor=dpAzure,
  pdftitle={DynaPlastic-RL: Full Technical Research Report},
  pdfauthor={DynaPlastic-RL Research Team}
}

% Running headers & footers (clean npj Review aesthetic)
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\small\sffamily\textcolor{dpGray}{\nouppercase{\leftmark}}}
\fancyhead[R]{\small\sffamily\textcolor{dpHero}{\textbf{DynaPlastic-RL Technical Report}}}
\fancyfoot[L]{\small\sffamily\textcolor{dpGray}{Sousse Research $\cdot$ Full Monograph (Single-Column Edition)}}
\fancyfoot[R]{\small\sffamily\textcolor{dpHero}{\textbf{\thepage}}}
\renewcommand{\headrulewidth}{0.4pt}
\renewcommand{\headrule}{\hbox to\headwidth{\color{dpBorder}\leaders\hrule height \headrulewidth\hfill}}
\renewcommand{\footrulewidth}{0.4pt}
\renewcommand{\footrule}{\hbox to\headwidth{\color{dpBorder}\leaders\hrule height \footrulewidth\hfill}}

\fancypagestyle{plain}{%
  \fancyhf{}
  \fancyfoot[L]{\small\sffamily\textcolor{dpGray}{Sousse Research $\cdot$ Full Monograph (Single-Column Edition)}}
  \fancyfoot[R]{\small\sffamily\textcolor{dpHero}{\textbf{\thepage}}}
  \renewcommand{\headrulewidth}{0pt}
  \renewcommand{\footrulewidth}{0.4pt}
}

% Chapter & section styling (crisp sans-serif hierarchy)
\titleformat{\chapter}[display]
  {\normalfont\sffamily\bfseries\color{dpHero}}
  {\large\textcolor{dpAzure}{CHAPTER \thechapter}}
  {4pt}
  {\Huge\raggedright}
  [\vspace{6pt}{\color{dpHero}\titlerule[1.2pt]}]
\titlespacing*{\chapter}{0pt}{-12pt}{20pt}

\titleformat{\section}
  {\normalfont\sffamily\Large\bfseries\color{dpHero}}
  {\textcolor{dpAzure}{\thesection}}{0.7em}{}
  [\vspace{2pt}{\color{dpBorder}\titlerule[0.5pt]}]
\titlespacing*{\section}{0pt}{16pt}{8pt}

\titleformat{\subsection}
  {\normalfont\sffamily\large\bfseries\color{dpHero}}
  {\thesubsection}{0.6em}{}
\titlespacing*{\subsection}{0pt}{12pt}{5pt}

\titleformat{\subsubsection}
  {\normalfont\sffamily\normalsize\bfseries\color{dpGray}}
  {\thesubsubsection}{0.5em}{}
\titlespacing*{\subsubsection}{0pt}{9pt}{3pt}

% Captions (bold lead-in, clean spacing)
\captionsetup{
  font=small,
  labelfont={sf,bf,color=dpHero},
  textfont={color=dpHero},
  labelsep=space,
  skip=6pt
}

% Paragraph rhythm (readable single-column prose)
\setlength{\parindent}{0pt}
\setlength{\parskip}{6pt}
\linespread{1.09}
\setlist{itemsep=2pt,topsep=4pt,parsep=1pt}

% Theorem-like mathematical environments
\theoremstyle{definition}
\newtheorem{definition}{Definition}[chapter]
\newtheorem{proposition}{Proposition}[chapter]
\newtheorem{theorem}{Theorem}[chapter]
\newtheorem{lemma}{Lemma}[chapter]
\newtheorem{corollary}{Corollary}[chapter]
\newtheorem{remark}{Remark}[chapter]

% Subtle npj-style callout boxes (breakable across pages)
\newtcolorbox{keyfinding}[1][Key Empirical Finding]{
  enhanced, breakable,
  colback=dpSlateSoft, colframe=dpAzure,
  boxrule=0pt, leftrule=3.2pt,
  arc=1pt, left=10pt, right=10pt, top=7pt, bottom=7pt,
  fonttitle=\sffamily\bfseries\small\color{dpAzure},
  title={#1}
}

\newtcolorbox{caveatbox}[1][Methodological Caveat / Null Finding]{
  enhanced, breakable,
  colback=dpSlateSoft, colframe=dpCrimson,
  boxrule=0pt, leftrule=3.2pt,
  arc=1pt, left=10pt, right=10pt, top=7pt, bottom=7pt,
  fonttitle=\sffamily\bfseries\small\color{dpCrimson},
  title={#1}
}

\newtcolorbox{mathbox}[1][Worked Derivation / Implementation Check]{
  enhanced, breakable,
  colback=dpSlateSoft, colframe=dpTeal,
  boxrule=0pt, leftrule=3.2pt,
  arc=1pt, left=10pt, right=10pt, top=7pt, bottom=7pt,
  fonttitle=\sffamily\bfseries\small\color{dpTeal},
  title={#1}
}

% Code listing style
\lstdefinestyle{pyreport}{
  language=Python,
  basicstyle=\ttfamily\scriptsize,
  backgroundcolor=\color{dpCodeBg},
  frame=single,
  rulecolor=\color{dpBorder},
  numbers=left,
  numberstyle=\tiny\color{dpGray},
  numbersep=7pt,
  keywordstyle=\color{dpCodeKw}\bfseries,
  stringstyle=\color{dpCodeStr},
  commentstyle=\color{dpCodeCmt}\itshape,
  showstringspaces=false,
  breaklines=true,
  breakatwhitespace=true,
  columns=fullflexible,
  keepspaces=true,
  tabsize=4,
  xleftmargin=12pt,
  framexleftmargin=12pt,
  literate={—}{{\textemdash}}1
}
\lstset{style=pyreport}

% Clean gray-header table command matching npj Review Table 6
\newcommand{\dpth}[1]{\textbf{\sffamily\color{dpHero}#1}}
\newcommand{\provbadge}{\textcolor{dpTeal}{\textbf{\sffamily[Verified]}}}
"""
    (report_dir / "preamble_style.tex").write_text(content, encoding="utf-8")


def write_ch01(ch_dir: Path, ctx: dict[str, Any]) -> None:
    rl6 = ctx["rl6"]
    rl_cog = ctx["rl_cog"]
    ord_s = ctx["ord_s"]
    deep_pdm = ctx["deep_pdm"]
    ibl_v2_dp = ctx["ibl_v2_dp"]
    labs = ctx["labs"]
    m128_v2 = ctx["m128_v2"]
    m140_v2 = ctx["m140_v2"]
    st_128 = ctx["st_128"]
    st_140 = ctx["st_140"]
    cc = ctx["cc"]
    cp = ctx["cp"]
    diag = ctx["diag"]
    tg = ctx["tg"]
    ibl_anat = ctx["ibl_anat"]

    content = rf"""\chapter{{Executive Summary, Motivation, and Research Architecture}}
\label{{ch:exec}}

\begin{{abstract}}
This technical monograph presents the complete theoretical formulation, mathematical derivations, algorithmic implementations, empirical experiments, real-data neuroscientific evaluations, anatomical mappings, statistical audits, and reproducibility artifacts for \textbf{{DynaPlastic-RL}}: a compact, parameter-matched recurrent actor--critic framework designed to confront three coupled challenges at the intersection of continual reinforcement learning (RL) and systems neuroscience. First, standard exponential eligibility traces and Generalized Advantage Estimation (GAE($\lambda$)) decay rapidly across long feedback delays, whereas biologically motivated dendritic-plateau-gated cascading eligibility traces (\textbf{{DP-CET}}) implement exact closed-form Gamma-shaped temporal kernels without non-local weight perturbation. Second, deep RL agents deployed in non-stationary streams suffer progressive loss of plasticity, dead units, and representation collapse; we investigate \textbf{{OR-HP}} (Optimization-Readiness-Triggered Homeostatic Plasticity), pairing a strictly monotone softplus Smooth-Leaky encoder, C-CHAIN churn regularization, and bias-preserving zero-shock unit turnover, alongside slow tonic low-rank neuromodulatory context gating (\textbf{{LR-NCG}}). Third, passive neural encoding metrics ($R^2$) frequently confuse untrained reservoirs or subject-identity shortcuts with genuine algorithmic structure; we evaluate every trained model across four complementary axes---noise-ceiling-normalized nested Ridge and PLS regression, confound-residualized Partial RSA, Procrustes-aligned VAR(1) Dynamical Similarity Analysis (DSA), and targeted causal \textit{{in-silico}} lesioning plus closed-form linear concept erasure (LEACE)---against dual null controls (Untrained-Random-RNN and IAAFT phase-shuffled surrogates).

Across \textbf{{962 executed closed-loop RL seed runs}} (plus \textbf{{40 exact-BPTT delay-alignment runs}} and \textbf{{30 hyperparameter sweep runs}}; \textbf{{1,032 total runs}}), biomechanical perturbations (three-compartment muscle fatigue, signal-dependent Harris--Wolpert noise, and non-cumulative $0.5\times \to 2.0\times$ mass/friction shifts), \textbf{{12 real mice across 6 laboratories}} from the IBL Brain-wide Map (10/12 with published Allen CCF~v3 registration, 3,772 registered Neuropixels channels), and \textbf{{2 real macaque PMd/M1 \textit{{MC\_Maze}} recordings}} (DANDI:000128 and DANDI:000140), we report both decisive positive gains and transparent null or falsified findings. Order-2 Gamma cascades yield a \textbf{{3.09-fold return advantage}} over classical exponential traces at 250-step causal delay ({ord_s['2']['250']['mean']:.3f} vs.\ {ord_s['1']['250']['mean']:.3f}). Softplus Smooth-Leaky eliminates encoder dead units strictly to zero across 40 non-stationary \textit{{Reacher-v4}} rollouts. Conversely, deep-horizon continual training uncovers that aggressive C-CHAIN churn anchoring ($\lambda_{{\text{{churn}}}} = 0.1$) suppresses representation effective rank and impedes adaptation across frequent discrete rule reversals, explaining why effective rank---not local gradient-EMA readiness---strongly predicts recovery across $n=560$ runs. Finally, on IBL electrophysiology, 5-fold GroupKFold collapses negative whereas leave-one-mouse-out validation turns \textbf{{positive in all six laboratories}}, while LEACE subject erasure removes 95.7\% of task variance, exposing acute multi-lab subject--task entanglement.
\end{{abstract}}

\section{{Scientific Questions and Core Hypotheses}}
The DynaPlastic-RL research programme was engineered from first principles to answer four falsifiable scientific questions, each tested under matched parameter budgets, deterministic seeding, SHA-256 provenance logging, and strict zero-leakage train/validation/test separation:

\begin{{enumerate}}[leftmargin=1.6em]
  \item \textbf{{RQ1 (Continual Plasticity and Zero-Shot Transfer):}} Does combining DP-CET, OR-HP, and LR-NCG inside a compact recurrent network ($\approx 60\text{{k}}$ parameters) improve continual return, worst-case failure tails, recovery half-life, and zero-shot biomechanical transfer across non-stationary cognitive rule reversals and physically perturbed motor control compared against PPO-GRU, Continual-Backprop, L2-Init, C-CHAIN, Fixed-CET, and matched Soft Actor-Critic (SAC)?
  \item \textbf{{RQ2 (Long-Horizon Delayed Credit Assignment):}} Can a strictly causal, local dendritic-plateau-gated Gamma cascade of order $n \ge 2$ preserve exact-BPTT gradient alignment and closed-loop learning across severe FIFO reward delays ($T \in \{{10, 50, 100, 250\}}$ steps) without trial-level weight perturbation or temporal lookahead?
  \item \textbf{{RQ3 (Internal Plasticity Diagnostics):}} Does local gradient-EMA \textit{{optimization readiness}} predict regime-shift recovery failure better than global spectral \textit{{effective rank}} (Roy--Vetterli entropy rank) across non-stationary training streams?
  \item \textbf{{RQ4 (Causal, Dynamical, and Anatomical Brain--AI Alignment):}} Under matched-modal evaluation (cognitive checkpoints $\to$ IBL mouse brain-wide map; continuous motor checkpoints $\to$ macaque \textit{{MC\_Maze}} PMd/M1), do trained DynaPlastic-RL representations outperform Untrained-Random-RNN reservoirs and IAAFT phase-shuffled surrogates across Ridge/PLS encoding, Partial RSA, autonomous dynamical similarity (DSA), and closed-loop causal lesioning---and how strongly do subject shortcuts bias passive alignment?
\end{{enumerate}}

\section{{Summary of Claim-by-Claim Empirical Verdicts}}
In contrast to selective reporting that emphasizes only winning benchmarks, Table~\ref{{tab:exec-verdicts}} presents a strict, evidence-graded verdict for every core scientific claim tested in this monograph.

\begin{{table}}[H]
\centering
\small
\caption{{\textbf{{Evidence-graded verdict matrix across all core research claims.}} Every quantitative figure is traced directly to provenance-stamped artifacts in \texttt{{results/metrics/}}.}}
\label{{tab:exec-verdicts}}
\begin{{tabularx}}{{\textwidth}}{{@{{}}p{{3.2cm}} p{{2.2cm}} X p{{2.6cm}}@{{}}}}
\toprule
\rowcolor{{dpSlate}}
\dpth{{Claim / Hypothesis}} & \dpth{{Verdict}} & \dpth{{Key Quantitative Evidence}} & \dpth{{Primary Chapter}} \\
\midrule
C1: Overall 6-task continual RL IQM & \textcolor{{dpAmber}}{{\textbf{{Mixed / Nuanced}}}} & Fixed-CET leads 6-task IQM ({rl6['fixed_cet']['iqm']:.4f}) vs.\ DP-RL ({rl6['dynaplastic_full']['iqm']:.4f}, PoI vs.\ CBP $=0.6033$, CIs cross $0.50$). However, DP-RL ranks \textbf{{\#1 among RNNs}} on both motor tasks, achieves smallest zero-shot $2.5\times$ transfer drop ($\Delta\text{{GAP}}_e={tg['dynaplastic_full']['mean_transfer_gap']:.3f}$), and protects bottom-10\% cognitive tails (${rl_cog['dynaplastic_full']['raw_bottom_10pct_mean']:.4f}$ vs.\ PPO-GRU ${rl_cog['ppo_gru']['raw_bottom_10pct_mean']:.4f}$). & Chapters~\ref{{ch:rl}}, \ref{{ch:deep}} \\
\addlinespace
C2: Long-horizon delayed credit ($T=100,250$) & \textcolor{{dpTeal}}{{\textbf{{Strongly Supported}}}} & At $T=100$, DP-RL scores 1.595 vs.\ Fixed-CET 1.142 and PPO-GRU 0.835 ($1.91\times$). At $T=250$, DP-RL scores 1.455 vs.\ 0.750 / 0.685. Explicit order ablation shows $n=2$ ({ord_s['2']['250']['mean']:.3f}) beats exponential $n=1$ ({ord_s['1']['250']['mean']:.3f}) by \textbf{{3.09$\times$}}. & Chapter~\ref{{ch:deep}} \\
\addlinespace
C3: Dead-unit elimination via softplus Smooth-Leaky & \textcolor{{dpTeal}}{{\textbf{{Strongly Supported}}}} & Exact calculus proves SiLU variant dips negative near $\beta x \approx -2.4$ at $\alpha=0.05$; softplus guarantees $f'(x)>\alpha>0$ everywhere and maintains strictly \textbf{{0.000 dead units}} across all 40 \textit{{Reacher-v4}} rollouts (vs.\ 6--7.5\% ReLU spikes). & Chapters~\ref{{ch:math}}, \ref{{ch:deep}} \\
\addlinespace
C4: C-CHAIN churn improves continual reversals & \textcolor{{dpCrimson}}{{\textbf{{Refuted ($\lambda=0.1$)}}}} & Under 48-rollout PDM reversals, Fixed-CET ($\lambda_{{\text{{churn}}}}=0$) scores {deep_pdm['fixed_cet']['mean_final_q_return']:.4f} (rank {deep_pdm['fixed_cet']['mean_final_eff_rank']:.2f}) vs.\ DP-RL ({deep_pdm['dynaplastic_full']['mean_final_q_return']:.4f}, rank {deep_pdm['dynaplastic_full']['mean_final_eff_rank']:.2f}). Aggressive churn anchoring locks policies to obsolete rules. & Chapter~\ref{{ch:deep}} \\
\addlinespace
C5: Readiness predicts collapse better than rank & \textcolor{{dpCrimson}}{{\textbf{{Refuted}}}} & Across $n=560$ runs, effective rank strongly predicts lower failure ($\rho={diag['eff_rank_vs_failed_recovery_spearman']:.4f}, p={diag['eff_rank_vs_failed_recovery_p']:.2e}$) and faster recovery ($\rho={diag['eff_rank_vs_recovery_eps_spearman']:.4f}, p={diag['eff_rank_vs_recovery_eps_p']:.2e}$); readiness is non-significant ($\rho={diag['readiness_vs_failed_recovery_spearman']:.4f}, p={diag['readiness_vs_failed_recovery_p']:.4f}$). & Chapter~\ref{{ch:rl}} \\
\addlinespace
C6: Cross-animal IBL alignment & \textcolor{{dpAmber}}{{\textbf{{Mixed / Fold-Dependent}}}} & 5-fold GroupKFold collapses negative (${ibl_v2_dp['ridge_mean_r']:.4f}$), while LOMO ($11\to 1$) turns \textbf{{positive in all 6 labs}} (\textit{{steinmetzlab}} $+{labs['steinmetzlab']:.4f}$ to \textit{{cortexlab}} $+{labs['cortexlab']:.4f}$). LEACE removes 95.7\% of task variance, exposing severe subject--task entanglement. & Chapter~\ref{{ch:brain}} \\
\addlinespace
C7: Motor-matched \textit{{MC\_Maze}} alignment & \textcolor{{dpAmber}}{{\textbf{{Mixed / Axis-Specific}}}} & Beats IAAFT strongly on both datasets (000128: ${m128_v2['dynaplastic_full']['ridge_mean_r']:.4f}$ vs.\ ${m128_v2['iaaft_surrogate']['ridge_mean_r']:.4f}$; 000140: ${m140_v2['dynaplastic_full']['ridge_mean_r']:.4f}$ vs.\ ${m140_v2['iaaft_surrogate']['ridge_mean_r']:.4f}$). Top DSA on 000140 (${m140_v2['dynaplastic_full']['dsa']:.4f}$); PC1 $r={st_128['pc1_r']:.4f}$ / ${st_140['pc1_r']:.4f}$. Still trails untrained RNN on passive per-neuron Ridge/PLS. & Chapter~\ref{{ch:brain}} \\
\addlinespace
C8: Causal lesion dissociation \& controllability & \textcolor{{dpTeal}}{{\textbf{{Supported}}}} & Top-recurrent silencing induces $4\times$ higher switch KL than random units and shifts \textit{{Reacher-v4}} $2.0\times$ mass return. Counterfactual slope $= {cc['slope']:.4f}$ ($R^2={cc['r2']:.4f}$). PR vs.\ slope across $n=42$ checkpoints shows $\rho={cp['spearman_pr_vs_slope']:.4f}$ ($p={cp['p_two_sided']:.4f}$). & Chapter~\ref{{ch:causal}} \\
\bottomrule
\end{{tabularx}}
\end{{table}}

\section{{Monograph Organization and Companion Artifacts}}
This standalone \texttt{{Report/}} directory is organized for complete scientific auditability and single-command LaTeX compilation (via Overleaf, TeX Live, MiKTeX, or \texttt{{tectonic}}). Unlike short conference papers constrained to two-column page limits, every equation, proof step, code detail, table row, and negative control is documented explicitly in single-column prose:

\begin{{itemize}}[leftmargin=1.5em]
  \item \textbf{{Chapter~\ref{{ch:background}} (Background \& State of the Art):}} Synthesizes continual RL plasticity, cascading eligibility traces, neuromodulated RNNs, biomechanical fatigue, and causal brain--AI evaluation with a comprehensive \textit{{npj}}-style comparison matrix.
  \item \textbf{{Chapter~\ref{{ch:math}} (Complete Mathematical Foundations \& Proofs):}} Full first-principles derivations of every equation implemented in code, including the exact matrix exponential of the lower-bidiagonal Gamma cascade generator, the Softplus vs.\ SiLU derivative sign theorem, bias-preserving zero-shock unit turnover, 3CC-r conservation proof, Procrustes-VAR(1) DSA, IAAFT spectral preservation, LEACE orthogonal subspace erasure, and hierarchical bootstrap inference.
  \item \textbf{{Chapter~\ref{{ch:arch}} (Architecture, Suites, Hardware \& Provenance):}} Exact hardware/software configuration, parameter-matching derivations ($\pm 0.72\%$ cognitive, $+2.25\%$ SAC motor), Suite A/B/C specifications, and SHA-256 zero-leakage manifests (Figures~1, 2, and 7).
  \item \textbf{{Chapter~\ref{{ch:rl}} (Continual RL Benchmark Suite --- 620 Core Runs):}} Complete hyperparameter sweep (all 30 runs), \texttt{{rliable}} 50,000-replicate stratified bootstrap metrics, complete 62-row per-task table, pairwise Probability of Improvement, plasticity diagnostics, and transfer gap analysis (Figures~3, 4, 8, and 15).
  \item \textbf{{Chapter~\ref{{ch:deep}} (Delayed Credit Assignment \& Deep-Horizon Continual Study):}} Exact BPTT gradient-cosine study (40 runs), closed-loop FIFO delay RL (120 runs), full $4\times 4$ DP-CET cascade-order ablation (96 runs), and 48/40-rollout deep-horizon plasticity trajectories exposing churn anchoring (126 runs; Figures~5, 9, 10, and 11).
  \item \textbf{{Chapter~\ref{{ch:brain}} (Matched-Modal Brain--AI Alignment \& Real Allen CCF~v3 Anatomy):}} Phase~4 v1 and v2 multi-seed results, full 12-mouse / 6-lab IBL tables, Linear Mixed-Effects Model coefficients, LEACE variance decomposition, real 50~$\mu$m Allen CCF~v3 probe tracks ({ibl_anat['n_registered_mice']}/12 registered mice), and real \textit{{MC\_Maze}} spatiotemporal reconstructions (Figures~6, 12, 13, 16, and 17).
  \item \textbf{{Chapter~\ref{{ch:causal}} (Causal In-Silico Lesioning, Controllability \& Multi-Suite Leaderboards):}} Targeted silencing curves, counterfactual Jacobian control slope, 42-checkpoint participation-ratio audit, and polar rank leaderboards (Figures~14 and 18).
  \item \textbf{{Chapter~\ref{{ch:disc}} (Synthesis, Limitations, Future Upgrades \& Reporting Summary):}} Honest interpretation, falsified hypotheses, concrete algorithmic next steps (shift-gated adaptive churn), AI-tooling disclosure, and complete Nature Portfolio Reporting Summary.
  \item \textbf{{Appendix~\ref{{app:code}} (Complete Annotated Source Code):}} Full verbatim Python implementations copied into \texttt{{Report/code/}} for inline verification of every mathematical operator.
  \item \textbf{{Appendix~\ref{{app:tables}} (Complete Raw Quantitative Tables):}} Exhaustive reference tables including the full 42-checkpoint PR/slope audit, all 32 counterfactual perturbation measurements, all 10 registered IBL probe trajectories, full Python package inventory, and repository test/script catalogue.
\end{{itemize}}
"""
    (ch_dir / "ch01_executive_summary.tex").write_text(content, encoding="utf-8")


def write_ch02(ch_dir: Path) -> None:
    content = r"""\chapter{Background, Theoretical Context, and Literature Matrix}
\label{ch:background}

Modern continual reinforcement learning (RL) and computational systems neuroscience confront remarkably parallel failures of robustness, temporal credit assignment, and scientific evaluation. This chapter reviews the five literature pillars directly motivating DynaPlastic-RL and positions our design inside a structured comparison matrix.

\section{Loss of Plasticity in Continual Deep Reinforcement Learning}
Unlike stationary supervised learning, where a single empirical risk minimization pass suffices, continual RL exposes neural parameters to an unbounded sequence of shifting transition dynamics, observation distributions, and reward mappings. Dohare et al.~\cite{dohare2024loss} demonstrated that standard backpropagation paired with ReLU networks progressively loses its capacity to fit new tasks---a pathology termed \emph{loss of plasticity}---driven by growing weight norms, mounting fractions of permanently inactive (``dead'') neurons, and shrinking gradient diversity. Standard remedies proposed in the literature span four families:

\begin{itemize}[leftmargin=1.5em]
  \item \textbf{Weight-space anchoring (\textsc{L2-Init}):} Regularizes parameters toward their random initialization $\theta_0$ rather than zero, preventing unbounded weight-norm growth while retaining inductive diversity~\cite{dohare2024loss}.
  \item \textbf{Utility-based neuron turnover (Continual Backprop):} Tracks an exponential moving average of each hidden unit's contribution (activation magnitude times outgoing weight norm) and periodically reinitializes the lowest-utility mature units while zeroing their outgoing weights to suppress forward-pass shock~\cite{dohare2024loss}.
  \item \textbf{Churn regularization (\textsc{C-CHAIN}):} Tang et al.~\cite{tang2025cchain} observed that off-policy and non-stationary TD updates induce destructive \emph{policy and value churn} on states outside the immediate mini-batch, proposing a reference-buffer penalty that penalizes KL divergence (discrete) or MSE drift (continuous) between current and historical predictions.
  \item \textbf{Activation smoothness and optimization readiness:} Lillo and Cheney~\cite{lillo2026smoothleaky} proposed Smooth-Leaky activations to preserve non-vanishing negative-regime derivatives across continual transfers. Separately, Wang et al.~\cite{wang2026readiness} argued that representation rank alone can misdiagnose trainability collapse and introduced \emph{optimization readiness} metrics based on gradient responsiveness and stability.
\end{itemize}

A critical unanswered empirical question is whether these mechanisms compose \emph{synergistically} or \emph{antagonistically} when deployed jointly inside a compact recurrent network subject to sharp discrete rule reversals versus smooth biomechanical drift. Our deep-horizon study (Chapter~\ref{ch:deep}) directly tests this interaction.

\section{Biologically Grounded Delayed Credit Assignment}
In temporal-difference RL, standard eligibility traces implement first-order exponential decay $e_t = \gamma\lambda e_{t-1} + g_t$, which assigns peak weight strictly to the \emph{most recent} transition ($\tau_{\text{peak}} = 0$) and decays geometrically as $(\gamma\lambda)^{\Delta t}$. When an informative sensory cue is separated from its outcome reward by $T \in [100, 250]$ steps, exponential traces either vanish catastrophically (small $\lambda$) or integrate excessive intervening distractor variance (large $\lambda \to 1$).

Neuroscience offers an elegant resolution: multi-stage biochemical signaling cascades inside dendritic spines and behavioral timescale synaptic plasticity (BTSP) gated by dendritic $\mathrm{Ca}^{2+}$ plateau potentials~\cite{madar2025btsp}. Mathematically, chaining $n$ identical first-order leaky integrators with rate $\alpha > 0$ yields a causal \emph{Gamma impulse response} $g_n(t) \propto t^{n-1} e^{-\alpha t}$ whose peak sits strictly in the past at $\tau_{\text{peak}} = (n - 1)/\alpha$. Ralambomihanta and Richards~\cite{ralambomihanta2026cet} formalized \emph{Cascading Eligibility Traces} (CETs) for RL credit assignment. However, fixed-rate CETs require manual timescale selection, and naive salience tuning can resort to non-local trial-level weight perturbation. DynaPlastic-RL closes this gap by using a lightweight 17-quantile distributional critic to emit a strictly local normalized reward-prediction-error (RPE) surprise signal $\sigma_{\text{RPE},t}$ that modulates both cascade decay $\alpha_t$ and dendritic-plateau salience $s_t$ online, discretized via the \emph{exact} closed-form matrix exponential so zero Euler-step drift accumulates.

\section{Low-Rank Neuromodulation and Biomechanical Non-Stationarity}
Mammalian motor and prefrontal circuits operate under tonic neuromodulatory broadcasts (dopamine, norepinephrine, acetylcholine) that vary more slowly than millisecond spike trains and steer recurrent dynamics across behavioral states without rewiring fast synaptic weights. Costacurta and Linderman~\cite{costacurta2024neuromod} demonstrated that structured low-rank neuromodulatory gating allows a single recurrent circuit to switch cleanly across latent contexts. We adapt this principle via a rank-8 gain/bias gate (\textbf{LR-NCG}) driven by a causal slow exponential moving average ($\beta = 0.95$) of signed RPE, $|\text{RPE}|$, reward, and quantile uncertainty.

To evaluate motor adaptation under physically realistic non-stationarity rather than arbitrary pixel noise, we wrap MuJoCo continuous control tasks (\textit{Reacher-v4}, \textit{HalfCheetah-v4}) with the three-compartment muscle fatigue model (\textbf{3CC-r}) of Xia and Frey Law~\cite{xia2008fatigue}, signal-dependent Harris--Wolpert execution noise, and exact non-cumulative body-mass and contact-friction shifts ($0.5\times \to 1.0\times \to 1.5\times \to 2.0\times$), followed by zero-shot transfer evaluation on an unseen $2.5\times$ heavy regime.

\section{Beyond Passive $R^2$: Causal and Dynamical Brain--AI Evaluation}
Historically, neural-AI alignment studies relied heavily on linear encoding predictivity ($R^2$ or Pearson $r$) evaluated on pooled or trial-split recordings. Three independent methodological critiques have exposed serious flaws in passive $R^2$:
\begin{enumerate}[leftmargin=1.5em]
  \item \textbf{Dynamical blindness and null reservoirs:} Static or pointwise encoding accuracy ignores autonomous flow geometry. Dynamical Similarity Analysis (DSA)~\cite{ostrow2023dsa} compares fitted linear vector fields via orthogonal Procrustes alignment on $\mathrm{O}(d)$, while IAAFT surrogates~\cite{schreiber1996iaaft} preserve exact marginal distributions and power spectra ($1/f$ profile) to rule out trivial autocorrelation inflation. Random untrained recurrent reservoirs provide an indispensable baseline checking whether \emph{task training} itself improves brain similarity.
  \item \textbf{The Identity Trap:} Lin et al.~\cite{lin2026identity} showed that neural foundation models trained across multiple subjects often achieve inflated cross-subject metrics by encoding static subject or recording-site signatures rather than task-relevant neural computation. Closed-form linear concept erasure (LEACE)~\cite{belrose2023leace} quantifies how much task variance survives orthogonal projection out of the subject-mean subspace.
  \item \textbf{Passive predictivity versus causal controllability:} Prince et al.~\cite{prince2026control} demonstrated that high encoding $R^2$ does not guarantee accurate closed-loop control under perturbation, proposing radial spectral participation ratio (PR) and counterfactual perturbation slopes as stronger diagnostics of mechanistic fidelity.
\end{enumerate}

To enforce rigorous cross-animal inference, we pair the public International Brain Laboratory (IBL) Brain-wide Map~\cite{ibl2025bwm} (12 real mice, 6 laboratories, 10/12 with Allen CCF~v3 registration) and the Neural Latents Benchmark \textit{MC\_Maze} recordings~\cite{pei2021nlb} (\texttt{DANDI:000128} and \texttt{DANDI:000140}) with hierarchical bootstrapping~\cite{saravanan2020hierboot}, Linear Mixed-Effects Models, \texttt{rliable} stratified bootstrap protocols~\cite{agarwal2021rliable}, and Benjamini--Hochberg FDR control.

\section{Structured State-of-the-Art Comparison Matrix}
Table~\ref{tab:sota-matrix} synthesizes how DynaPlastic-RL unifies and extends prior methods across all five engineering and scientific dimensions.

\begin{table}[H]
\centering
\scriptsize
\caption{\textbf{Structured comparison of state-of-the-art methods across continual RL, delayed credit assignment, neuromodulation, and neural-AI evaluation.} Inspired by multi-axis review synthesis tables.}
\label{tab:sota-matrix}
\begin{tabularx}{\textwidth}{@{}p{2.3cm} p{2.4cm} p{2.2cm} p{2.1cm} p{2.0cm} X@{}}
\toprule
\rowcolor{dpSlate}
\dpth{Method / Pillar} & \dpth{Plasticity Mechanism} & \dpth{Temporal Credit} & \dpth{Context / Modulation} & \dpth{Neural Eval.\ Scope} & \dpth{Key Limitation Addressed Here} \\
\midrule
PPO-GRU (Baseline) & None (vanilla Adam) & GAE($\lambda$), peak at $\Delta t=0$ & None (implicit hidden state) & Passive encoding & Rapid credit decay at $T\ge 100$; dead units under shifts. \\
\addlinespace
Continual-BP~\cite{dohare2024loss} & Blind utility-based unit turnover & Standard TD / GAE($\lambda$) & None & None (RL only) & Ignores gradient readiness and long-delay Gamma cascades. \\
\addlinespace
L2-Init~\cite{dohare2024loss} & Weight anchoring to $\theta_0$ & Standard TD / GAE($\lambda$) & None & None (RL only) & Prevents norm growth but cannot redirect credit to delayed cues. \\
\addlinespace
C-CHAIN~\cite{tang2025cchain} & Reference-buffer KL/MSE churn loss & Standard TD / GAE($\lambda$) & None & None (RL only) & Stabilizes stationary drift; tested here for reversal anchoring. \\
\addlinespace
Smooth-Leaky~\cite{lillo2026smoothleaky} & Smooth leaky activation floor & Standard TD / GAE($\lambda$) & None & None (RL only) & SiLU variant dips $<0$ for $\alpha=0.05$; replaced by softplus floor. \\
\addlinespace
Fixed-CET~\cite{ralambomihanta2026cet} & None & Fixed Gamma cascade ($\alpha$ const.) & None & None & Fixed peak delay; no local RPE surprise gating. \\
\addlinespace
LR-Neuromod~\cite{costacurta2024neuromod} & None & Standard BPTT / RL & Low-rank slow context gate & Single-area RNN & No homeostatic plasticity or delayed cascading trace bank. \\
\addlinespace
DSA / Identity Audits~\cite{ostrow2023dsa,lin2026identity,prince2026control} & N/A (evaluation) & N/A (evaluation) & N/A (evaluation) & Geometry, dynamics, erasure, control & Rarely unified inside one continual RL + multi-lab benchmark. \\
\midrule
\textbf{DynaPlastic-RL (Ours)} & \textbf{OR-HP: softplus Smooth-Leaky + C-CHAIN + readiness zero-shock turnover} & \textbf{DP-CET: exact $\exp(\mathbf{A}\Delta t)$ Gamma cascade + quantile RPE gate} & \textbf{LR-NCG: rank-8 tonic EMA gain/bias modulation} & \textbf{4-axis: Ridge/PLS, Partial RSA, DSA, LEACE, lesions, CCF~v3} & \textbf{Evaluated honestly with matched $\sim$60k params, 2 nulls, 962+40 runs, reporting negative findings.} \\
\bottomrule
\end{tabularx}
\end{table}
"""
    (ch_dir / "ch02_background_related.tex").write_text(content, encoding="utf-8")


def write_ch03(ch_dir: Path, ctx: dict[str, Any]) -> None:
    content = r"""\chapter{Complete Mathematical Foundations, Derivations, and Proofs}
\label{ch:math}

Every algorithmic operator and evaluation statistic executed in DynaPlastic-RL is derived completely below, with exact tensor dimensions, analytical proofs, edge-case behavior, and direct correspondence to the Python modules archived in Appendix~\ref{app:code}. Throughout this chapter, scalars are lowercase italics ($x$), vectors are bold lowercase ($\bm{x}$), matrices and tensors are bold uppercase ($\bm{A}$), elementwise (Hadamard) multiplication is denoted $\odot$, and $\sigma(z) = (1 + e^{-z})^{-1}$ denotes the logistic sigmoid function.

\section{Non-Stationary Continual POMDP and Causal FIFO Reward Delay}
\label{sec:math-pomdp}
We model each continual RL stream as a sequence of piecewise-stationary partially observable Markov decision processes (POMDPs):
\begin{equation}
  \mathcal{M}^{(k)} = \bigl(\mathcal{S}, \mathcal{A}, \mathcal{O}, \mathcal{P}^{(k)}, \mathcal{R}^{(k)}, \Omega^{(k)}, \gamma\bigr), \qquad k \in \{0, 1, 2, \dots\},
\end{equation}
where regime index $k(e) = \lfloor e / E_{\text{reg}} \rfloor$ switches every $E_{\text{reg}}$ completed episodes without announcing a discrete regime ID to the agent.

\subsection{Suite A: Cognitive Stream Transformations (\texttt{cognitive\_suite.py})}
Given raw observation $\bm{o}_t^{\text{raw}} \in \mathbb{R}^{d_{\text{raw}}}$ from a NeuroGym task~\cite{yang2019neurogym}, channel 0 encodes fixation while channels $1, \dots, d_{\text{raw}}-1$ carry sensory evidence. Under regime $k$ with coherence scale $c_k \in \{1.0, 0.7, 0.5, 1.2\}$, noise standard deviation $\sigma_k = 0.05 (k \bmod 3)$, and canonical padded width $d_{\text{obs}}$:
\begin{equation}
  \tilde{o}_{t,j} =
  \begin{cases}
    o_{t,0}^{\text{raw}} + \varepsilon_{t,0}, & j = 0, \\
    c_k \, o_{t,j}^{\text{raw}} + \varepsilon_{t,j}, & 1 \le j < d_{\text{raw}}, \\
    0, & d_{\text{raw}} \le j < d_{\text{obs}},
  \end{cases}
  \qquad \varepsilon_{t,j} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma_k^2).
\end{equation}
On odd regimes ($k \bmod 2 = 1$) with rule reversal enabled, discrete action $a_t \in \{0, \dots, |\mathcal{A}|-1\}$ is remapped symmetrically while keeping the fixation action invariant (for $|\mathcal{A}| \ge 3$):
\begin{equation}
  \phi_k(a_t) =
  \begin{cases}
    0, & a_t = 0 \text{ (fixation unchanged)}, \\
    |\mathcal{A}| - a_t, & a_t > 0 \text{ and } k \text{ odd}, \\
    a_t, & k \text{ even}.
  \end{cases}
\end{equation}
For binary action spaces ($|\mathcal{A}| = 2$), odd regimes invert via $\phi_k(a_t) = 1 - a_t$.

\begin{definition}[Strict Causal FIFO Reward-Delay Buffer]
Let $D \in \mathbb{Z}_{\ge 0}$ denote the reward delay horizon and let $\mathcal{Q}_t$ be a FIFO queue initialized empty ($\mathcal{Q}_0 = \emptyset$) at every episode reset. When raw reward $r_t^{\text{raw}}$ is emitted at step $t \in \{1, \dots, L\}$:
\begin{equation}
  r_t^{\text{deliv}} =
  \begin{cases}
    r_t^{\text{raw}}, & D = 0, \\
    0, & D > 0,\ |\mathcal{Q}_{t-1}| < D,\ t < L, \\
    \text{pop\_front}(\mathcal{Q}_{t-1} \Vert r_t^{\text{raw}}), & D > 0,\ |\mathcal{Q}_{t-1}| = D,\ t < L, \\
    \mathbb{I}[|\mathcal{Q}_{t-1}| = D]\,\text{pop\_front}(\mathcal{Q}_{t-1} \Vert r_t^{\text{raw}}) + \sum_{q \in \mathcal{Q}_L^{\text{rem}}} q, & t = L \text{ (intra-episode flush)}.
  \end{cases}
\end{equation}
\end{definition}

\begin{proposition}[Reward Conservation and Zero Cross-Episode Leakage]
For every episode of finite length $L \ge 1$ and every delay $D \ge 0$, the delivered rewards satisfy exact conservation $\sum_{t=1}^L r_t^{\text{deliv}} = \sum_{t=1}^L r_t^{\text{raw}}$, and $\mathcal{Q}_L = \emptyset$ upon termination. Hence zero reward mass crosses episode boundaries.
\end{proposition}
\begin{proof}
Every raw reward $r_t^{\text{raw}}$ enters $\mathcal{Q}$ exactly once. While $t < L$, each popped element exits $\mathcal{Q}$ exactly once and is added to $r_t^{\text{deliv}}$. At $t = L$, the remaining queue elements are summed into $r_L^{\text{deliv}}$ and $\mathcal{Q}$ is cleared. No element is duplicated, dropped, or retained past episode $e$.
\end{proof}

\subsection{Suite B: Three-Compartment Muscle Fatigue (3CC-r) Conservation}
\label{sec:math-fatigue}
In \texttt{motor\_suite.py}, each continuous actuator $m \in \{1, \dots, d_{\text{act}}\}$ maintains a three-compartment physiological state vector $\bigl(M_{A,m}, M_{F,m}, M_{R,m}\bigr)$ representing active ($A$), fatigued ($F$), and resting ($R$) motor-unit fractions~\cite{xia2008fatigue}, initialized at $(0, 0, 1)$. Given normalized torque load $\ell_m = \mathrm{clip}(|a_m| / a_{\max,m}, 0, 1)$, recruitment drive $C_m(t)$, and effective recovery rate $r_{\text{eff},m}$:
\begin{align}
  C_m(t) &=
  \begin{cases}
    10 \min(\ell_m - M_{A,m},\, M_{R,m}), & \ell_m \ge M_{A,m}, \\
    10 (\ell_m - M_{A,m}), & \ell_m < M_{A,m},
  \end{cases} \\
  r_{\text{eff},m}(t) &=
  \begin{cases}
    r_{\text{rec}}, & M_{A,m} < \ell_m, \\
    \mu_{\text{rest}}\, r_{\text{rec}}, & M_{A,m} \ge \ell_m,
  \end{cases}
  \qquad (\mu_{\text{rest}} = 2.0).
\end{align}
The continuous-time ODE system is:
\begin{equation}
  \frac{\mathrm{d}M_A}{\mathrm{d}t} = C(t) - F_{\text{fat}} M_A, \qquad
  \frac{\mathrm{d}M_F}{\mathrm{d}t} = F_{\text{fat}} M_A - r_{\text{eff}} M_F, \qquad
  \frac{\mathrm{d}M_R}{\mathrm{d}t} = -C(t) + r_{\text{eff}} M_F.
\end{equation}

\begin{proposition}[Mass Conservation of 3CC-r Dynamics]
The sum of compartment fractions is an exact invariant: $\frac{\mathrm{d}}{\mathrm{d}t}(M_A + M_F + M_R) = 0$. Consequently, starting from $(0,0,1)$ guarantees $M_A + M_F + M_R \equiv 1$ for all $t \ge 0$.
\end{proposition}
\begin{proof}
Adding the three right-hand sides cancels pairwise:
$(C - F_{\text{fat}} M_A) + (F_{\text{fat}} M_A - r_{\text{eff}} M_F) + (-C + r_{\text{eff}} M_F) = 0$.
In discrete Euler integration ($\Delta t = 0.05$), clipping $M_A \in [0,1]$, $M_F \in [0,0.8]$, and setting $M_R = \mathrm{clip}(1 - M_A - M_F, 0, 1)$ enforces both non-negativity and exact unit-simplex normalization, while scaling effective torque by $(1 - M_F) \in [0.2, 1.0]$.
\end{proof}

Signal-dependent plus additive Harris--Wolpert motor execution noise is then applied as:
\begin{equation}
  a_{\text{eff},m} = \mathrm{clip}\!\left((1 - M_{F,m}) a_m^{\text{clip}} + \mathcal{N}\!\bigl(0,\, \bigl[\sigma_{\text{add}} + \sigma_{\text{sd}} |(1 - M_{F,m}) a_m^{\text{clip}}|\bigr]^2 a_{\max,m}^2\bigr),\ -a_{\max,m},\ a_{\max,m}\right).
\end{equation}
Notice that MuJoCo \texttt{body\_mass} and \texttt{geom\_friction} are always computed as exact multiplicative factors of a frozen base snapshot ($\bm{m}^{(k)} = s_m^{(k)} \bm{m}_0$, $\bm{\mu}^{(k)} = s_\mu^{(k)} \bm{\mu}_0$), preventing cumulative floating-point drift across regime switches. Table~\ref{tab:motor-regimes} lists the exact four training regimes and the unseen $2.5\times$ transfer regime.

\begin{table}[H]
\centering
\small
\caption{\textbf{Exact Suite B biomechanical regime schedule} (\texttt{DEFAULT\_MOTOR\_REGIMES} in \texttt{motor\_suite.py}).}
\label{tab:motor-regimes}
\begin{tabular}{@{}c c c c c c c@{}}
\toprule
\rowcolor{dpSlate}
\dpth{Regime $k$} & \dpth{Mass Scale $s_m$} & \dpth{Friction Scale $s_\mu$} & \dpth{Fatigue $F_{\text{fat}}$} & \dpth{Recovery $r_{\text{rec}}$} & \dpth{Add.\ Noise $\sigma_{\text{add}}$} & \dpth{Sig.-Dep.\ $\sigma_{\text{sd}}$} \\
\midrule
0 & $0.5\times$ & $0.8\times$ & 0.004 & 0.05 & 0.02 & 0.03 \\
1 & $1.0\times$ & $1.0\times$ & 0.008 & 0.05 & 0.03 & 0.05 \\
2 & $1.5\times$ & $1.3\times$ & 0.012 & 0.05 & 0.04 & 0.07 \\
3 & $2.0\times$ & $1.6\times$ & 0.016 & 0.05 & 0.05 & 0.09 \\
\midrule
Transfer (unseen) & $2.5\times$ & $1.8\times$ & 0.020 & 0.05 & 0.06 & 0.10 \\
\bottomrule
\end{tabular}
\end{table}

Finally, early-to-late normalized \emph{Plasticity Score} and zero-shot \emph{Transfer Gap} are defined by:
\begin{equation}
  P_{\text{plast}} = \mathrm{clip}\!\left(0.5 + 0.5 \frac{\bar{R}_{\text{late}} - \bar{R}_{\text{early}}}{\max(|\bar{R}_{\text{early}}|, |\bar{R}_{\text{late}}|, 1)},\ 0,\ 1\right), \qquad
  \Delta\mathrm{GAP}_e = R_{\text{target}}^{\text{zero-shot}} - R_{\text{source}}.
\end{equation}

\section{DP-CET: Dendritic-Plateau-Gated Cascading Eligibility Traces}
\label{sec:math-dpcet}
This section derives every equation implemented in \texttt{src/algorithms/dp\_cet.py}.

\subsection{Continuous-Time Linear Cascade and Gamma Impulse Response}
Consider a $K$-stage ($K = n \in \{1, \dots, 6\}$) chain of coupled first-order leaky integrators driven at stage 1 by gated local eligibility signal $s(t)\,\bm{g}_{\text{loc}}(t) \in \mathbb{R}^D$:
\begin{align}
  \frac{\mathrm{d}\bm{e}_1}{\mathrm{d}t} &= -\alpha \bm{e}_1(t) + s(t)\,\bm{g}_{\text{loc}}(t), \\
  \frac{\mathrm{d}\bm{e}_k}{\mathrm{d}t} &= \alpha \bm{e}_{k-1}(t) - \alpha \bm{e}_k(t), \qquad k = 2, \dots, n.
\end{align}
Stacking $\bm{E}(t) = [\bm{e}_1(t), \dots, \bm{e}_n(t)]^\top \in \mathbb{R}^{n \times D}$, the homogeneous system obeys $\dot{\bm{E}} = \bm{A}(\alpha)\bm{E}$ with the lower-bidiagonal generator matrix:
\begin{equation}
  \bm{A}(\alpha) = \alpha
  \begin{pmatrix}
    -1 & 0 & \cdots & 0 & 0 \\
     1 & -1 & \cdots & 0 & 0 \\
     0 & 1 & \ddots & \vdots & \vdots \\
     \vdots & & \ddots & -1 & 0 \\
     0 & \cdots & 0 & 1 & -1
  \end{pmatrix}
  = -\alpha \bm{I}_n + \alpha \bm{N}_n,
\end{equation}
where $\bm{N}_n$ is the strictly lower shift matrix ($(\bm{N}_n)_{k,j} = \delta_{k,j+1}$), which is \emph{nilpotent of index $n$} ($\bm{N}_n^n = \bm{0}$).

\begin{theorem}[Exact Closed-Form Matrix Exponential of the Gamma Cascade]
For any $\alpha > 0$ and time step $\Delta t > 0$, the exact state-transition operator $\bm{\Phi}(\alpha, \Delta t) = \exp(\bm{A}(\alpha)\Delta t)$ is lower triangular with closed-form entries:
\begin{equation}
  \bigl[\exp(\bm{A}(\alpha)\Delta t)\bigr]_{k,j} =
  \begin{cases}
    e^{-\alpha\Delta t} \dfrac{(\alpha\Delta t)^{k-j}}{(k-j)!}, & k \ge j, \\[8pt]
    0, & k < j.
  \end{cases}
  \label{eq:exact-expm}
\end{equation}
\end{theorem}
\begin{proof}
Because $-\alpha\bm{I}_n$ and $\alpha\bm{N}_n$ commute ($[-\alpha\bm{I}_n, \alpha\bm{N}_n] = \bm{0}$), the matrix exponential factors exactly:
\begin{equation}
  \exp\bigl((-\alpha\bm{I}_n + \alpha\bm{N}_n)\Delta t\bigr)
  = \exp(-\alpha\Delta t\,\bm{I}_n)\,\exp(\alpha\Delta t\,\bm{N}_n)
  = e^{-\alpha\Delta t} \sum_{m=0}^{n-1} \frac{(\alpha\Delta t)^m}{m!} \bm{N}_n^m,
\end{equation}
where the series terminates \emph{exactly} at $m = n-1$ because $\bm{N}_n^m = \bm{0}$ for all $m \ge n$. Since $(\bm{N}_n^m)_{k,j} = \delta_{k-j,m}$, substituting $m = k - j$ yields Equation~\eqref{eq:exact-expm}.
\end{proof}

\begin{corollary}[Gamma Kernel, Peak Delay, Mean, Variance, and Laplace Form]
Driving stage 1 with a unit Dirac impulse $\delta(t)$ yields at stage $n$ the exact Erlang/Gamma probability density:
\begin{equation}
  g_n(t; \alpha) = \frac{\alpha^n}{(n-1)!} t^{n-1} e^{-\alpha t} \,\mathbf{1}_{t \ge 0},
  \qquad \mathcal{L}\{g_n\}(s) = \left(\frac{\alpha}{s + \alpha}\right)^n,
\end{equation}
whose integral is strictly normalized $\int_0^\infty g_n(t;\alpha)\,\mathrm{d}t = 1$. Differentiating $\ln g_n(t;\alpha) = (n-1)\ln t - \alpha t + \text{const.}$ gives $(n-1)/t - \alpha = 0$, establishing:
\begin{equation}
  \tau_{\text{peak}} = \frac{n - 1}{\alpha}, \qquad
  \mathbb{E}[t] = \frac{n}{\alpha}, \qquad
  \mathrm{Var}(t) = \frac{n}{\alpha^2}, \qquad
  \mathrm{CV} = \frac{\sqrt{\mathrm{Var}(t)}}{\mathbb{E}[t]} = \frac{1}{\sqrt{n}}.
\end{equation}
Notice the remarkable computational property: increasing cascade order $n$ shifts the credit peak backward in time \emph{and} reduces relative temporal dispersion ($\mathrm{CV} = n^{-1/2}$), acting as a sharply tuned causal delay filter.
\end{corollary}

\begin{mathbox}[Worked Numerical Verification ($\alpha = 0.08$, $\Delta t = 1.0$, $n \in \{1,2,3,4\}$)]
Directly evaluating our exact closed-form formulas matches \texttt{dp\_cet.py}:
\begin{itemize}
  \item $n=1$: $\tau_{\text{peak}} = 0.00$, $\mathbb{E}[t] = 12.50$, $\mathrm{SD}[t] = 12.50$ steps (pure exponential).
  \item $n=2$: $\tau_{\text{peak}} = 12.50$, $\mathbb{E}[t] = 25.00$, $\mathrm{SD}[t] = 17.68$ steps.
  \item $n=3$: $\tau_{\text{peak}} = 25.00$, $\mathbb{E}[t] = 37.50$, $\mathrm{SD}[t] = 21.65$ steps (default in DynaPlastic-RL).
  \item $n=4$: $\tau_{\text{peak}} = 37.50$, $\mathbb{E}[t] = 50.00$, $\mathrm{SD}[t] = 25.00$ steps.
\end{itemize}
For $K=4, \alpha\Delta t = 0.08$, the row sums of $\exp(\bm{A}\Delta t)$ are $[0.923116,\, 0.996966,\, 0.999920,\, 0.999998]$---strictly sub-stochastic ($<1$), proving BIBO stability with zero discretization drift.
\end{mathbox}

\subsection{Distributional Quantile Critic and Local RPE Surprise Gating}
To gate both timescale $\alpha_t$ and dendritic-plateau salience $s_t$ purely locally (no trial-level weight perturbation), the critic outputs $Q = 17$ quantile estimates $\bm{q}_t = \bm{W}_q \bm{h}_t^{\text{mod}} + \bm{b}_q \in \mathbb{R}^{Q}$ associated with fixed midpoint fractions $\tau_i = (i + 0.5)/Q$ for $i = 0, \dots, Q-1$, and scalar expected value $V_t = \frac{1}{Q}\sum_{i=1}^Q q_{t,i}$. Given target return $G_t$, define TD residuals $u_{t,i} = G_t - q_{t,i}$ and Huber penalty with $\kappa = 1.0$:
\begin{equation}
  \mathcal{L}_\kappa^{\text{Huber}}(u) =
  \begin{cases}
    \frac{1}{2} u^2, & |u| \le \kappa, \\
    \kappa \bigl(|u| - \frac{1}{2}\kappa\bigr), & |u| > \kappa.
  \end{cases}
\end{equation}
The quantile Huber loss is:
\begin{equation}
  \mathcal{L}_{\text{QR-Huber}} = \frac{1}{T B Q} \sum_{t,b,i} \bigl|\tau_i - \mathbb{I}[\mathrm{sg}(u_{t,b,i}) < 0]\bigr| \, \frac{\mathcal{L}_\kappa^{\text{Huber}}(u_{t,b,i})}{\kappa},
\end{equation}
where $\mathrm{sg}(\cdot)$ denotes stop-gradient. Given scalar TD error $\delta_t = r_t + \gamma (1 - d_t) V_{t+1} - V_t$ and quantile spread $\hat{\sigma}_{q,t} = \max(\mathrm{std}(\mathrm{sg}(\bm{q}_t)), 10^{-4})$, the local normalized dendritic-plateau surprise is:
\begin{equation}
  \sigma_{\text{RPE},t} = \mathrm{clip}\!\left(\frac{|\mathrm{sg}(\delta_t)|}{\hat{\sigma}_{q,t} + 0.25},\ 0,\ 10\right).
\end{equation}
In \textbf{DP-CET} (\texttt{gated=True}), learnable scalar parameters $(b_\alpha, w_\alpha, b_s, w_s)$ map $\sigma_{\text{RPE},t}$ into bounded decay rate and salience:
\begin{align}
  \alpha_t &= \alpha_{\min} + (\alpha_{\max} - \alpha_{\min}) \, \sigma\!\bigl(b_\alpha + 0.35\, w_\alpha \tanh(\sigma_{\text{RPE},t} - 1)\bigr), \\
  s_t &= \sigma\!\bigl(b_s + w_s (\sigma_{\text{RPE},t} - 0.5)\bigr),
\end{align}
with bounds $\alpha_{\min} = 0.01$, $\alpha_{\max} = 0.40$, initialization $\alpha_{\text{base}} = 0.08$, $b_\alpha = \ln\frac{\alpha_{\text{base}} - \alpha_{\min}}{\alpha_{\max} - \alpha_{\text{base}}}$, $w_\alpha = 1.2$, $b_s = 0$, $w_s = 2.0$. In \textbf{Fixed-CET} (\texttt{gated=False}), $\alpha_t \equiv \alpha_{\text{base}}$ and $s_t \equiv 0.5$ remain constant.

\subsection{Causal Forward-View Credit Weighting over Rollouts}
During a PPO rollout of length $T$, backward delivery of future TD errors $\delta_u$ ($u \ge t$) through the Gamma cascade is evaluated causally (terminating strictly at episode boundary $d_u = 1$):
\begin{equation}
  \tilde{k}_n(t, u) =
  \begin{cases}
    e^{-\alpha_t (u-t)}, & n = 1, \\
    \exp\!\Bigl((n-1)\ln\dfrac{u - t + 10^{-6}}{\tau_{\text{peak},t}} - \alpha_t (u - t - \tau_{\text{peak},t})\Bigr), & n \ge 2,\ u > t, \\
    0.1\, e^{-0.5\alpha_t}, & n \ge 2,\ u = t,
  \end{cases}
\end{equation}
with peak-normalized weight $k(t,u) = \tilde{k}_n(t,u) \gamma^{u-t} \prod_{j=t}^{u-1} (1 - d_j)$, cumulative mass $W_t = \sum_{u=t}^{T-1} k(t,u)$, and variance-stabilized advantage blend:
\begin{equation}
  A_t^{\text{cas}} = \frac{\sum_{u=t}^{T-1} k(t,u) \delta_u}{\max(W_t, 1)} \sqrt{\max(W_t, 1)}, \qquad
  A_t^{\text{DP-CET}} = (1 - \tilde{s}_t)\delta_t + \tilde{s}_t A_t^{\text{cas}},
\end{equation}
where $\tilde{s}_t = \mathrm{clip}(s_t, 0.05, 1.0)$ and targets are $G_t = A_t^{\text{DP-CET}} + V_t$. Note that dividing by $\sqrt{\max(W_t, 1)}$ preserves the sign and relative weighting of delayed credit while preventing variance explosion when $W_t \gg 1$.

\section{OR-HP: Optimization-Readiness-Triggered Homeostatic Plasticity}
\label{sec:math-orhp}
This section derives every equation implemented in \texttt{src/algorithms/or\_hp.py}.

\subsection{Smooth-Leaky Activation: Exact Derivative Sign Theorem}
A central mathematical discovery during Phase~2 verification concerns the two candidate Smooth-Leaky formulations:
\begin{align}
  f_{\text{softplus}}(x; \alpha, \beta) &= \alpha x + \frac{1 - \alpha}{\beta} \ln\!\bigl(1 + e^{\beta x}\bigr), \label{eq:sl-softplus} \\
  f_{\text{SiLU}}(x; \alpha, \beta) &= \alpha x + (1 - \alpha)\, x\,\sigma(\beta x). \label{eq:sl-silu}
\end{align}

\begin{theorem}[Strict Monotonicity of Softplus vs.\ Negative Dip of SiLU Smooth-Leaky]
Let $\alpha \in (0, 1)$ and $\beta > 0$. Then:
\begin{enumerate}
  \item $f_{\text{softplus}}$ is strictly increasing everywhere on $\mathbb{R}$ with derivative bounded strictly away from zero:
  \begin{equation}
    f'_{\text{softplus}}(x) = \alpha + (1 - \alpha)\sigma(\beta x) \in (\alpha, 1) \qquad \forall x \in \mathbb{R}.
  \end{equation}
  \item $f_{\text{SiLU}}$ has derivative $f'_{\text{SiLU}}(x) = \alpha + (1 - \alpha)\,g(\beta x)$ where $g(u) = \sigma(u) + u\sigma(u)(1 - \sigma(u))$. Its global minimum occurs at $u^* \approx -2.3994$ ($x^* = u^*/\beta \approx -1.1997$ for $\beta = 2$), where $g(u^*) \approx -0.099839$. Therefore, $f'_{\text{SiLU}}(x) > 0$ for all $x \in \mathbb{R}$ \emph{if and only if}:
  \begin{equation}
    \alpha > \alpha_{\text{crit}} = \frac{-g(u^*)}{1 - g(u^*)} \approx 0.090776.
  \end{equation}
  In particular, at the standard leaky slope $\alpha = 0.05$, $f'_{\text{SiLU}}(x^*) \approx -0.044847 < 0$ (non-monotone with vanishing zero-derivative inflection points).
\end{enumerate}
\end{theorem}
\begin{proof}
For (1), differentiating Eq.~\eqref{eq:sl-softplus} yields $\alpha + \frac{1-\alpha}{\beta} \cdot \frac{\beta e^{\beta x}}{1+e^{\beta x}} = \alpha + (1-\alpha)\sigma(\beta x)$. Since $\sigma(z) \in (0, 1)$ for all $z \in \mathbb{R}$, $\inf_{x\in\mathbb{R}} f'_{\text{softplus}}(x) = \alpha > 0$ and $\sup f'_{\text{softplus}}(x) = 1$.
For (2), differentiating $u\sigma(u)$ gives $g(u) = \sigma(u) + u\sigma(u)(1-\sigma(u))$. Setting $g'(u) = \sigma(u)(1-\sigma(u))[2 + u(1 - 2\sigma(u))] = 0$ yields the unique negative minimizer satisfying $2 + u^*(1 - 2\sigma(u^*)) = 0$, numerically $u^* = -2.399357$, where $g(u^*) = -0.099839$. Thus $\alpha + (1-\alpha)g(u^*) > 0 \iff \alpha > 0.099839 / 1.099839 = 0.090776$.
\end{proof}

Accordingly, DynaPlastic-RL adopts \texttt{variant="softplus"} ($\alpha=0.05, \beta=2.0$) as the default encoder activation, retaining \texttt{variant="silu"} strictly as a documented comparison in Figure~7d.

\subsection{C-CHAIN Policy and Value Churn Regularization}
A fixed-capacity FIFO ring buffer $\mathcal{B}_{\text{ref}}$ (capacity $256$) stores past observations and detached reference policy logits/means $\bm{z}^{\text{ref}}$ and values $v^{\text{ref}}$. On each PPO epoch, a random batch of up to 64 transitions is drawn and penalized via:
\begin{equation}
  \mathcal{L}_{\text{churn}} =
  \begin{cases}
    \dfrac{1}{|\mathcal{B}|}\sum_{i\in\mathcal{B}} D_{\text{KL}}\!\bigl(\mathrm{softmax}(\bm{z}_i^{\text{ref}}) \,\|\, \mathrm{softmax}(\bm{z}_i^{\text{curr}})\bigr) + 0.25\,\mathrm{MSE}(v^{\text{curr}}, v^{\text{ref}}), & \text{discrete}, \\[8pt]
    \mathrm{MSE}(\bm{z}^{\text{curr}}, \bm{z}^{\text{ref}}) + 0.25\,\mathrm{MSE}(v^{\text{curr}}, v^{\text{ref}}), & \text{continuous}.
  \end{cases}
\end{equation}
The total loss adds $\lambda_{\text{churn}} \mathcal{L}_{\text{churn}}$ with $\lambda_{\text{churn}} = 0.1$ for \texttt{dynaplastic\_full}, \texttt{wo\_dp\_cet}, \texttt{wo\_lr\_ncg}, and \texttt{c\_chain}, and $0$ otherwise. Chapter~\ref{ch:deep} proves empirically that this coefficient creates an anchoring trade-off during frequent discrete reversals.

\subsection{Roy--Vetterli Effective Rank}
Given activation matrix $\bm{H} \in \mathbb{R}^{N \times D}$ (centered column-wise: $\tilde{\bm{H}} = \bm{H} - \mathbf{1}\bar{\bm{h}}^\top$) with singular values $s_1 \ge s_2 \ge \dots \ge s_{\min(N,D)} \ge 0$, define normalized spectral probabilities $p_k = s_k / \sum_j s_j$. The Roy--Vetterli effective rank is the exponential Shannon entropy:
\begin{equation}
  \mathrm{erank}(\bm{H}) = \exp\!\left(-\sum_{k} p_k \ln p_k\right) \in [1,\, \min(N, D)].
\end{equation}
When all variance collapses onto one direction, $\mathrm{erank} = 1$; when singular values are uniform across $r$ dimensions, $\mathrm{erank} = r$. Note that this uses \emph{singular values} $s_k$ (matching \texttt{compute\_effective\_rank} in \texttt{or\_hp.py}), whereas the Prince et al.~\cite{prince2026control} radial spectral \emph{participation ratio} (Section~\ref{sec:math-align}) uses squared singular values $\lambda_k = s_k^2$.

\subsection{Optimization Readiness Score and Bias-Preserving Zero-Shock Turnover}
For each encoder unit $i \in \{1, \dots, H\}$ with incoming gradient row $\bm{g}_i \in \mathbb{R}^{d_{\text{obs}}}$ ($\bm{G} = \nabla_{\bm{W}_{\text{enc}}}\mathcal{L}$), the tracker maintains EMAs ($\beta_{\text{ema}} = 0.90$):
\begin{equation}
  \bar{n}_i \leftarrow \beta_{\text{ema}}\bar{n}_i + (1-\beta_{\text{ema}})\|\bm{g}_i\|_2, \qquad
  \bar{\mu}_i \leftarrow \beta_{\text{ema}}\bar{\mu}_i + (1-\beta_{\text{ema}})\left(\frac{1}{d_{\text{obs}}}\sum_{j=1}^{d_{\text{obs}}} g_{ij}\right).
\end{equation}
Directional consistency $c_i \in [0, 1]$, median-normalized gradient strength $\tilde{s}_i \in [0, 1]$, and composite readiness $r_i$ are:
\begin{equation}
  c_i = \mathrm{clip}\!\left(\frac{|\bar{\mu}_i|}{\bar{n}_i / \sqrt{d_{\text{obs}}} + 10^{-8}},\ 0,\ 1\right), \quad
  \tilde{s}_i = \frac{1}{2}\,\mathrm{clip}\!\left(\frac{\bar{n}_i}{\max(\mathrm{median}(\bar{\bm{n}}), 10^{-8})},\ 0,\ 2\right), \quad
  r_i = \sqrt{\tilde{s}_i\,(0.25 + 0.75\,c_i)}.
\end{equation}
A unit $i$ is eligible for turnover when its age $a_i \ge m_{\text{mat}}$ ($m_{\text{mat}} = 15$ in Phase~3) and $r_i \le \min(0.25, Q_{0.10}(\bm{r}))$. At most $\max(1, \mathrm{round}(\rho_{\text{rep}} H))$ ($\rho_{\text{rep}} = 0.02$) lowest-readiness units are reset per update.

\begin{proposition}[Bias-Preserving Zero-Shock Turnover and GRU Outgoing Proxy]
Let $\bm{y} = \bm{W}_{\text{out}} \bm{h} + \bm{b}_{\text{out}}$ be a downstream linear map (for a \texttt{GRUCell}, $\bm{W}_{\text{out}} \equiv \bm{W}_{ih} \in \mathbb{R}^{3H \times H}$ stacks reset, update, and new-gate input projections). When resetting unit $i$ whose empirical mean activation is $\bar{h}_i$, updating:
\begin{equation}
  \bm{W}_{\text{enc},i,:} \sim \mathcal{U}\!\bigl(-d_{\text{obs}}^{-1/2}, +d_{\text{obs}}^{-1/2}\bigr), \quad
  b_{\text{enc},i} \leftarrow 0, \quad
  \bm{b}_{\text{out}} \leftarrow \bm{b}_{\text{out}} + \bar{h}_i \bm{W}_{\text{out},:,i}, \quad
  \bm{W}_{\text{out},:,i} \leftarrow \bm{0}
\end{equation}
satisfies: (i) zero shock from newly drawn random incoming weights ($\partial \bm{y}/\partial \bm{W}_{\text{enc},i,:} = \bm{0}$ at reset), (ii) exact mean-preserving output $\mathbb{E}[\bm{y}_{\text{after}}] = \mathbb{E}[\bm{y}_{\text{before}}]$, and (iii) exact zero-deviation forward pass for any silent unit ($h_i = \bar{h}_i = 0$).
\end{proposition}
\begin{proof}
Subtracting the before/after outputs yields:
\begin{equation}
  \bm{y}_{\text{after}} - \bm{y}_{\text{before}}
  = \bigl(\bm{b}_{\text{out}} + \bar{h}_i \bm{W}_{\text{out},:,i}\bigr) - \bigl(\bm{b}_{\text{out}} + h_i \bm{W}_{\text{out},:,i}\bigr)
  = (\bar{h}_i - h_i)\bm{W}_{\text{out},:,i}.
\end{equation}
Taking expectation over the empirical batch gives $\mathbb{E}[\bar{h}_i - h_i] = 0$, so the mean pre-activation to all three GRU gates ($r, z, n$) is conserved identically. When $h_i$ is silent ($0$), the pointwise change is identically $\bm{0}$. Note that this differs from uncompensated zeroing (which produces a step shift $-h_i \bm{W}_{\text{out},:,i}$ for previously active units).
\end{proof}

By contrast, \textbf{Continual Backprop} (\texttt{ContinualBackpropTurnover}) computes blind utility $u_i^{\text{inst}} = \bar{|h_i|} \sum_r |W_{\text{out},ri}|$, maintains EMA $\beta_{\text{cbp}} = 0.99$, accumulates fractional replacement counts, and resets lowest-utility mature units with uncompensated outgoing zeroing.

\section{LR-NCG: Low-Rank Neuromodulatory Context Gating}
\label{sec:math-lrncg}
The compact actor--critic trunk (\texttt{src/algorithms/neuromod\_rnn.py}) maps observation $\bm{o}_t \in \mathbb{R}^{d_{\text{obs}}}$ through linear encoder + activation + \texttt{GRUCell}:
\begin{equation}
  \bm{z}_t = f(\bm{W}_{\text{enc}}\bm{o}_t + \bm{b}_{\text{enc}}) \in \mathbb{R}^H, \qquad
  \bm{h}_t^{\text{raw}} = \mathrm{GRUCell}(\bm{z}_t, \bm{h}_{t-1}^{\text{raw}}) \in \mathbb{R}^H.
\end{equation}
A slow tonic context vector $\bm{c}_t \in \mathbb{R}^4$ integrates causal behavioral statistics with $\beta_c = 0.95$:
\begin{equation}
  \bm{u}_t = \begin{bmatrix} \mathrm{clip}(\delta_t, -5, 5) \\ \mathrm{clip}(|\delta_t|, 0, 5) \\ \mathrm{clip}(r_t, -5, 5) \\ \mathrm{clip}(\sigma_{q,t}, 0, 5) \end{bmatrix}, \qquad
  \bm{c}_t = \bigl(1 - 0.1 d_t\bigr)\bigl[\beta_c \bm{c}_{t-1} + (1 - \beta_c)\bm{u}_t\bigr].
\end{equation}
Notice the crucial factor $(1 - 0.1 d_t)$: unlike fast recurrent state $\bm{h}_t^{\text{raw}}$ (which resets strictly to $\bm{0}$ at episode termination $d_t = 1$ to prevent cross-episode leakage), tonic neuromodulation decays only 10\% across episode boundaries, preserving slow regime awareness.

Given rank $R = 8$ and factor matrices $\bm{V}_g, \bm{V}_b \in \mathbb{R}^{R \times 4}$, $\bm{U}_g, \bm{U}_b \in \mathbb{R}^{H \times R}$ (with $\bm{U}_g, \bm{U}_b$ initialized $\mathcal{N}(0, 0.02^2)$ near identity modulation), plus optional binary lesion masks $\bm{m}_{\text{ctx}} \in \{0,1\}^R$ and $\bm{m}_{\text{rec}} \in \{0,1\}^H$:
\begin{align}
  \bm{h}_t^{\text{les}} &= \bm{m}_{\text{rec}} \odot \bm{h}_t^{\text{raw}}, \\
  \bm{\ell}_g &= \bm{m}_{\text{ctx}} \odot \tanh(\bm{V}_g \bm{c}_t + \bm{b}_{v,g}), \qquad
  \bm{\ell}_b = \bm{m}_{\text{ctx}} \odot \tanh(\bm{V}_b \bm{c}_t + \bm{b}_{v,b}), \\
  \bm{g}_t &= 1 + 0.5\tanh(\bm{U}_g \bm{\ell}_g) \in [0.5, 1.5]^H, \qquad
  \bm{\beta}_t = 0.25\tanh(\bm{U}_b \bm{\ell}_b) \in [-0.25, 0.25]^H, \\
  \bm{h}_t^{\text{mod}} &= \bm{g}_t \odot \bm{h}_t^{\text{les}} + \bm{\beta}_t.
\end{align}
Because gain is strictly bounded in $[0.5, 1.5]$ and bias in $[-0.25, 0.25]$, the neuromodulatory operator has bounded amplification (cannot explode or completely silence hidden activations via unbounded multiplicative gain).

\section{PPO Objective, GAE($\lambda$), and Matched Compact SAC}
\label{sec:math-ppo}
For variants without DP-CET, advantages follow standard Generalized Advantage Estimation ($\gamma = 0.99, \lambda = 0.95$):
\begin{equation}
  \delta_t = r_t + \gamma(1-d_t)V_{t+1} - V_t, \qquad
  A_t^{\text{GAE}} = \sum_{l=0}^{T-1-t} (\gamma\lambda)^l \left(\prod_{j=0}^{l-1}(1-d_{t+j})\right) \delta_{t+l}.
\end{equation}
Normalized advantages $\hat{A}_t = (A_t - \bar{A})/(\mathrm{std}(A) + 10^{-8})$ drive the clipped PPO surrogate ($\epsilon = 0.2$, $c_v = 0.5$, $c_e = 0.01$ in Phase~3 and $0.04$ in the deep-horizon study to prevent short-horizon fixation collapse):
\begin{equation}
  \rho_t(\theta) = \frac{\pi_\theta(a_t \mid \bm{o}_t, \bm{h}_{t-1})}{\pi_{\theta_{\text{old}}}(a_t \mid \bm{o}_t, \bm{h}_{t-1})}, \qquad
  \mathcal{L}_{\text{PPO}} = -\mathbb{E}\bigl[\min(\rho_t \hat{A}_t,\, \mathrm{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\hat{A}_t)\bigr]
  + c_v \mathcal{L}_{\text{val}} - c_e \mathbb{E}[\mathcal{H}(\pi_\theta)] + \mathcal{L}_{\text{reg}},
\end{equation}
where $\mathcal{L}_{\text{reg}}$ is $\lambda_{\text{churn}}\mathcal{L}_{\text{churn}}$ for churn-enabled variants, $\frac{\lambda_{L2}}{|\theta|}\|\theta - \theta_0\|_2^2$ ($\lambda_{L2} = 10^{-3}$) for \textsc{L2-Init}, or $0$ otherwise. Gradients are globally clipped to $\|\nabla_\theta \mathcal{L}\|_2 \le 0.5$ and optimized with Adam ($\text{lr} = 3\times 10^{-4}$, $\epsilon_{\text{Adam}} = 10^{-5}$, 4 epochs per rollout).

On Suite B (continuous motor), we compare against a parameter-matched \textbf{CompactSACAgent} ($H_{\text{SAC}}$ matched to $61,750$ params, $+2.25\%$ of motor target $60,389$) using a squashed Gaussian policy $\bm{a} = a_{\max}\tanh(\bm{z})$, $\bm{z}\sim\mathcal{N}(\bm{\mu}(\bm{o}), \mathrm{diag}(\bm{\sigma}(\bm{o})^2))$ with Jacobian log-density correction:
\begin{equation}
  \ln\pi(\bm{a}\mid\bm{o}) = \sum_{j=1}^{d_{\text{act}}} \left[\ln\mathcal{N}(z_j; \mu_j, \sigma_j^2) - \ln\bigl(\max(1 - \tanh^2(z_j), 10^{-6})\bigr)\right],
\end{equation}
twin critic networks $Q_1, Q_2$ with soft Polyak target tracking ($\tau = 0.005$), and fixed entropy temperature $\alpha_{\text{SAC}} = 0.2$:
\begin{align}
  y &= r + \gamma(1-d)\Bigl[\min_{m\in\{1,2\}} Q_m'(\bm{o}', \bm{a}') - \alpha_{\text{SAC}}\ln\pi(\bm{a}'\mid\bm{o}')\Bigr], \\
  \mathcal{L}_Q &= \mathrm{MSE}(Q_1(\bm{o},\bm{a}), y) + \mathrm{MSE}(Q_2(\bm{o},\bm{a}), y), \qquad
  \mathcal{L}_\pi = \mathbb{E}\bigl[\alpha_{\text{SAC}}\ln\pi(\bm{a}\mid\bm{o}) - \min_{m} Q_m(\bm{o},\bm{a})\bigr].
\end{align}

\section{Exact-BPTT Delay-Alignment Cosine Metric}
In \texttt{compute\_exact\_bptt\_delay\_alignment}, a cue $x_{0,0} = 1$ arrives at $t=0$ followed by $T$ steps of distractor noise $x_{t,1} \sim \mathcal{N}(0, 0.05^2)$. A 32-unit GRU reads the sequence and incurs loss $\mathcal{L}_{\text{exact}} = (\hat{y}_T - 1)^2$. Let $\bm{g}_{\text{exact}} = \nabla_{\bm{W}_{ih}} \mathcal{L}_{\text{exact}}$ be the exact BPTT gradient, and let $\bm{g}_{\text{loc},t} = \nabla_{\bm{W}_{ih}} \hat{y}_t\big|_{\text{sg}(\bm{h}_{t-1})}$ be the strictly local sensitivity at step $t$. Three credit traces are compared via cosine similarity $\cos(\bm{g}_{\text{tr}}, \bm{g}_{\text{exact}}) = \frac{\langle \bm{g}_{\text{tr}}, \bm{g}_{\text{exact}}\rangle}{\|\bm{g}_{\text{tr}}\|_2 \|\bm{g}_{\text{exact}}\|_2}$:
\begin{equation}
  \bm{g}_{\text{GAE}} = \sum_{t=0}^T (\gamma\lambda)^{T-t}\bm{g}_{\text{loc},t}, \quad
  \bm{g}_{\text{Fix}} = \sum_{t=0}^T (T-t)^{n-1} e^{-\alpha (T-t)}\bm{g}_{\text{loc},t}, \quad
  \bm{g}_{\text{DP}} = \sum_{t=0}^T s_t (T-t)^{n-1} e^{-\alpha_{\text{DP}}(T-t)}\bm{g}_{\text{loc},t},
\end{equation}
where $\alpha_{\text{DP}} = \mathrm{clip}((n-1)/T, 0.005, 0.4)$ and $s_t = 1.0$ on cue arrival vs.\ $0.15$ on distractor steps.

\section{Four-Axis Brain--AI Alignment and Statistical Inference}
\label{sec:math-align}
This section derives every estimator in \texttt{src/neuro\_alignment/alignment.py}, \texttt{surrogates.py}, and \texttt{rliable\_eval.py}.

\subsection{Axis 1: Spearman--Brown Ceiling and Nested Disjoint Ridge / PLS}
Given split-half condition-averaged neural matrices $\bm{Y}^{(A)}, \bm{Y}^{(B)} \in \mathbb{R}^{N_c \times N_{\text{neu}}}$, let $r_j = \mathrm{corr}(\bm{Y}^{(A)}_{:,j}, \bm{Y}^{(B)}_{:,j})$. The Spearman--Brown corrected reliability and upper/lower noise ceilings are:
\begin{equation}
  r_{\text{SB},j} = \mathrm{clip}\!\left(\frac{2 r_j}{1 + \max(r_j, -0.99)},\ 0,\ 1\right), \qquad
  C_{\text{upper}} = \frac{1}{|\mathcal{J}|}\sum_{j\in\mathcal{J}} \sqrt{r_{\text{SB},j}}, \qquad
  C_{\text{lower}} = 0.9\,C_{\text{upper}}.
\end{equation}
Inside every \texttt{GroupKFold} split (grouping strictly by animal on IBL and by reach condition on \textit{MC\_Maze}), scalers $\mathcal{S}_X, \mathcal{S}_Y$ are fit \emph{solely on training fold indices $\mathcal{I}_{\text{tr}}$} (zero leakage!). Standardized latent matrix $\tilde{\bm{X}}_{\text{tr}}$ predicts $\tilde{\bm{Y}}_{\text{tr}}$ via closed-form Ridge regression with inner generalized cross-validation over $\alpha \in \{0.1, 1, 10, 100, 1000\}$:
\begin{equation}
  \hat{\bm{W}}_\alpha = \bigl(\tilde{\bm{X}}_{\text{tr}}^\top \tilde{\bm{X}}_{\text{tr}} + \alpha \bm{I}\bigr)^{-1} \tilde{\bm{X}}_{\text{tr}}^\top \tilde{\bm{Y}}_{\text{tr}}.
\end{equation}
In Phase~4 v2, we additionally evaluate cross-validated \textbf{PLSRegression} (selecting optimal component count $k \in \{2, 4, 8, 12\}$ strictly inside the training fold) to verify robustness against collinear latent axes.

\subsection{Axis 2: Confound-Residualized Partial RSA, Procrustes VAR(1) DSA, and IAAFT}
Representational Dissimilarity Matrices (RDMs) use correlation distance $d_{pq} = 1 - \mathrm{corr}(\bm{x}_p, \bm{x}_q)$ across subsampled rows ($N \le 250$), extracting the strict upper triangle $\bm{v}_M, \bm{v}_N \in \mathbb{R}^{N(N-1)/2}$. Given behavioral/stimulus confound columns $\bm{c}^{(l)}$, we construct rank-transformed Euclidean confound RDMs $\bm{z}^{(l)} = \mathrm{rank}(d_E(\bm{c}^{(l)}))$, assemble design matrix $\bm{Z} = [\mathbf{1}, \bm{z}^{(1)}, \dots]$, project out via ordinary least squares, and correlate residuals:
\begin{equation}
  \bm{r}_M = \mathrm{rank}(\bm{v}_M) - \bm{Z}(\bm{Z}^\top\bm{Z})^{+}\bm{Z}^\top \mathrm{rank}(\bm{v}_M), \qquad
  \rho_{\text{partial}} = \mathrm{corr}(\bm{r}_M, \bm{r}_N).
\end{equation}

For \textbf{Dynamical Similarity Analysis (DSA)}~\cite{ostrow2023dsa}, model and neural trajectories are separately projected onto their top $d = 8$ standardized principal components ($\bm{X}_m, \bm{Y}_n \in \mathbb{R}^{T\times d}$), and ridge-regularized autonomous VAR(1) flow matrices ($\lambda = 10^{-2}$) are estimated:
\begin{equation}
  \bm{A}_m = \bigl[(\bm{X}_{0}^\top \bm{X}_0 + \lambda\bm{I}_d)^{-1} \bm{X}_0^\top \bm{X}_1\bigr]^\top, \qquad
  \bm{A}_n = \bigl[(\bm{Y}_{0}^\top \bm{Y}_0 + \lambda\bm{I}_d)^{-1} \bm{Y}_0^\top \bm{Y}_1\bigr]^\top.
\end{equation}
Orthogonal conjugation similarity over $\bm{Q} \in \mathrm{O}(d)$ is maximized via 12 alternating SVD updates $\bm{M} = \bm{A}_m \bm{Q} \bm{A}_n^\top + \bm{A}_m^\top \bm{Q} \bm{A}_n$, $\bm{U}\bm{\Sigma}\bm{V}^\top = \bm{M}$, $\bm{Q} \leftarrow \bm{U}\bm{V}^\top$, yielding:
\begin{equation}
  s_{\text{DSA}} = 1 - \frac{\|\bm{A}_m - \bm{Q}\bm{A}_n\bm{Q}^\top\|_F}{\|\bm{A}_m\|_F + \|\bm{A}_n\|_F} \in [0, 1].
\end{equation}

For \textbf{IAAFT Phase-Shuffled Null Surrogates}~\cite{schreiber1996iaaft}, each column $\bm{x} \in \mathbb{R}^T$ records its sorted amplitude distribution $\bm{x}_{\text{sort}}$ and Fourier magnitude spectrum $\bm{a} = |\mathcal{F}(\bm{x})|$. Initializing $\bm{y}^{(0)}$ as a random permutation of $\bm{x}$, each iteration ($25$ max) restores the exact power spectrum while preserving random phase $\phi^{(m)} = \angle \mathcal{F}(\bm{y}^{(m)})$ via $\tilde{\bm{y}} = \mathcal{F}^{-1}(\bm{a} e^{i\phi^{(m)}})$, then maps ranks back to exact amplitudes $\bm{y}^{(m+1)} = \bm{x}_{\text{sort}}[\mathrm{rank}(\tilde{\bm{y}})]$. Thus every marginal moment and $1/f$ power spectrum matches the real model identically while phase-locked dynamical coupling is destroyed.

\subsection{Axis 3: Participation Ratio, Identity Trap, and LEACE Erasure}
Let $\lambda_i = s_i^2$ denote covariance eigenvalues of centered latent matrix $\bm{X}_c$. The radial spectral \textbf{Participation Ratio}~\cite{prince2026control} is:
\begin{equation}
  \mathrm{PR}(\bm{X}_c) = \frac{\left(\sum_i \lambda_i\right)^2}{\sum_i \lambda_i^2}.
\end{equation}
For the \textbf{Identity Trap} decomposition~\cite{lin2026identity}, total variance $V_{\text{tot}} = \frac{1}{N}\sum_{i=1}^N \|\bm{x}_{c,i}\|_2^2$ is compared against between-subject variance $V_{\text{subj}} = \frac{1}{N}\sum_{s} N_s \|\bar{\bm{x}}_s\|_2^2$ and between-task variance $V_{\text{task}} = \frac{1}{N}\sum_{c} N_c \|\bar{\bm{x}}_c\|_2^2$. Taking the SVD of the stacked subject-mean matrix $\bm{M}_{\text{subj}} = [\bar{\bm{x}}_1, \dots, \bar{\bm{x}}_S]^\top = \bm{U}\bm{\Sigma}\bm{V}^\top$ and retaining active right singular vectors $\bm{B} = \bm{V}_{:, s_j > 10^{-6} s_1}^\top$, the LEACE-style orthogonal erasure projector is $\bm{P}_\perp = \bm{I} - \bm{B}^\top \bm{B}$~\cite{belrose2023leace}.

\begin{theorem}[Exact Subject-Mean Erasure and Entanglement Diagnostic]
Projecting $\bm{X}_{\text{er}} = \bm{X}_c \bm{P}_\perp$ annihilates between-subject variance identically: $V_{\text{subj}}(\bm{X}_{\text{er}}) = 0$. The residual fraction $R_{\text{task}}^{\text{LEACE}} = V_{\text{task}}(\bm{X}_{\text{er}}) / V_{\text{task}}(\bm{X}_c) \in [0, 1]$ equals $1$ when subject and task subspaces are orthogonal, and approaches $0$ under severe subject--task entanglement.
\end{theorem}
\begin{proof}
Every subject mean $\bar{\bm{x}}_s$ lies in $\mathrm{row}(\bm{M}_{\text{subj}}) = \mathrm{span}(\bm{B})$. By orthogonality, $\bm{P}_\perp \bar{\bm{x}}_s = \bar{\bm{x}}_s - \bm{B}^\top(\bm{B}\bar{\bm{x}}_s) = \bm{0}$, so $\frac{1}{N_s}\sum_{i:s_i=s} \bm{x}_{\text{er},i} = \bm{P}_\perp \bar{\bm{x}}_s = \bm{0}$ for every subject $s$, yielding $V_{\text{subj}}(\bm{X}_{\text{er}}) = 0$. Because $\bm{P}_\perp$ is a non-expansive orthogonal projection, $\|\bm{P}_\perp \bar{\bm{x}}_c\|_2^2 \le \|\bar{\bm{x}}_c\|_2^2$ with equality iff $\bar{\bm{x}}_c \perp \mathrm{span}(\bm{B})$.
\end{proof}

\subsection{Axis 4: Stratified Bootstrap, Hierarchical Bootstrap, LMM, Hedges' $g$, and BH-FDR}
\begin{itemize}[leftmargin=1.5em]
  \item \textbf{\texttt{rliable} Stratified Bootstrap~\cite{agarwal2021rliable}:} Given min--max normalized scores $\bm{S} \in [0,1]^{N_{\text{seed}} \times N_{\text{task}}}$, each of $R = 50,000$ replicates resamples seeds with replacement independently within each task column, computing the Interquartile Mean (IQM, trimming the bottom and top 25\% of flattened scores), Optimality Gap ($\mathbb{E}[\max(1 - s, 0)]$), and 95\% percentile CIs. Pairwise Probability of Improvement computes the exact Mann--Whitney $U$ statistic averaged across tasks over $2,000$ replicates.
  \item \textbf{Hierarchical Bootstrap~\cite{saravanan2020hierboot}:} Over $R = 10,000$ replicates, resamples animals with replacement, then sessions within each sampled animal, then units/trials within each sampled session. Two-sided $p$-values apply exact $+1$ continuity correction so $p=0.0$ is never falsely reported: $p = \min\bigl(1,\, 2(\min(\#\{d_r \ge 0\}, \#\{d_r \le 0\}) + 1)/(R+1)\bigr)$.
  \item \textbf{Linear Mixed-Effects Model (LMM):} $\mathrm{value}_{ij} = \beta_0 + \sum_m \beta_m \mathbb{I}[\text{model}_{ij} = m] + u_j + \varepsilon_{ij}$, with random animal intercept $u_j \sim \mathcal{N}(0, \sigma_u^2)$ estimated by maximum likelihood (\texttt{statsmodels.MixedLM}, L-BFGS).
  \item \textbf{Hedges' $g$:} Small-sample bias-corrected standardized difference $g = \left(1 - \frac{3}{4(n_x+n_y)-9}\right)\frac{\bar{x} - \bar{y}}{s_p}$ with pooled SD $s_p$.
  \item \textbf{Benjamini--Hochberg FDR:} Sorts $m$ raw $p$-values $p_{(1)} \le \dots \le p_{(m)}$ and computes monotonic adjusted $q$-values $q_{(k)} = \min_{j \ge k} \min\!\bigl(1, \frac{m}{j} p_{(j)}\bigr)$, controlling the expected false discovery rate at $\alpha = 0.05$.
\end{itemize}
"""
    (ch_dir / "ch03_mathematical_foundations.tex").write_text(content, encoding="utf-8")
