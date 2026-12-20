# Nature Portfolio Reporting Summary (Programmatically Generated Draft)

## Hardware & Software Environment
- **OS:** Windows-10-10.0.26300-SP0
- **CPU:** AMD Ryzen 9 270 w/ Radeon 780M Graphics (8 physical / 16 logical cores, 4001 MHz)
- **RAM:** 31.263 GiB total
- **Python:** 3.11.9 (tags/v3.11.9:de54cf5, Apr  2 2024, 10:12:12) [MSC v.1938 64 bit (AMD64)]
- **PyTorch:** 2.16.0+cpu (CUDA available: False)
- **Key Packages:** numpy 2.4.6, scipy 1.17.1, gymnasium 0.29.1, mujoco 4.2.0, neurogym 1.0.8, rliable 1.2.0, statsmodels 0.15.0, ONE-api 3.6.2, dandi 0.86.0, pynwb 4.2.0

## Experimental Design & Sample Sizes
- **Continual RL seeds per algorithm per task:** n = 10 independent random seeds (unit of analysis: seed-task pair).
- **Cognitive tasks (Suite A):** PerceptualDecisionMaking-v0, DelayComparison-v0, ContextDecisionMaking-v0, GoNogo-v0
- **Motor tasks (Suite B):** Reacher-v4, HalfCheetah-v4
- **RL bootstrap replicates (`rliable`):** 50000 stratified bootstrap replicates (2000 for pairwise Probability of Improvement).

## Neural Datasets & Zero-Leakage Splits
- **ibl_brainwide_subset:** 12 subjects, 12 sessions, 32 neurons, 1440 valid samples (0 NaN margin samples), strategy=`animal_disjoint_60_20_20`, SHA-256=`630f9cc9c2e6129a...`.
- **mcmaze_000128:** 1 subjects, 1 sessions, 182 neurons, 5000 valid samples (398 NaN margin samples), strategy=`condition_disjoint_60_20_20_with_nan_margins`, SHA-256=`a35e4c5f3b8e7880...`.
- **mcmaze_000140:** 1 subjects, 1 sessions, 142 neurons, 1875 valid samples (148 NaN margin samples), strategy=`condition_disjoint_60_20_20_with_nan_margins`, SHA-256=`f453a39fc799b70d...`.

## Hierarchical Statistical Tests & Exact p-values (Phase 4)
### Dataset: ibl_brainwide_subset (`animal_disjoint`, n=32 neurons, n=12 subjects)
- `dynaplastic_full_vs_ppo_gru`: Δ=-0.0014, 95% CI [-0.0186, 0.0147], Hedges' g=-0.008, p=0.8803 (two-sided), q_FDR=0.9433, sig=False
- `dynaplastic_full_vs_continual_backprop`: Δ=0.0062, 95% CI [-0.0107, 0.0224], Hedges' g=0.035, p=0.4548 (two-sided), q_FDR=0.7972, sig=False
- `dynaplastic_full_vs_c_chain`: Δ=-0.0007, 95% CI [-0.0176, 0.0148], Hedges' g=-0.004, p=0.9433 (two-sided), q_FDR=0.9433, sig=False
- `dynaplastic_full_vs_fixed_cet`: Δ=0.0084, 95% CI [-0.0105, 0.0279], Hedges' g=0.048, p=0.379 (two-sided), q_FDR=0.7972, sig=False
- `dynaplastic_full_vs_wo_lr_ncg`: Δ=0.0066, 95% CI [-0.0115, 0.0229], Hedges' g=0.040, p=0.4556 (two-sided), q_FDR=0.7972, sig=False
- `dynaplastic_full_vs_untrained_random_rnn`: Δ=-0.0015, 95% CI [-0.0189, 0.0151], Hedges' g=-0.008, p=0.8753 (two-sided), q_FDR=0.9433, sig=False
- `dynaplastic_full_vs_iaaft_surrogate`: Δ=-0.1018, 95% CI [-0.2042, -0.0161], Hedges' g=-0.507, p=0.013 (two-sided), q_FDR=0.09099, sig=False
### Dataset: mcmaze_000128 (`condition_disjoint`, n=182 neurons, n=1 subjects)
- `dynaplastic_full_vs_ppo_gru`: Δ=-0.0056, 95% CI [-0.0077, -0.0035], Hedges' g=-0.081, p=1.163e-07 (two-sided (paired Wilcoxon; single monkey)), q_FDR=2.035e-07, sig=True
- `dynaplastic_full_vs_continual_backprop`: Δ=-0.0057, 95% CI [-0.0077, -0.0038], Hedges' g=-0.083, p=1.978e-08 (two-sided (paired Wilcoxon; single monkey)), q_FDR=6.921e-08, sig=True
- `dynaplastic_full_vs_c_chain`: Δ=-0.0056, 95% CI [-0.0078, -0.0035], Hedges' g=-0.081, p=9.012e-08 (two-sided (paired Wilcoxon; single monkey)), q_FDR=2.035e-07, sig=True
- `dynaplastic_full_vs_fixed_cet`: Δ=-0.0043, 95% CI [-0.0062, -0.0024], Hedges' g=-0.061, p=2.664e-05 (two-sided (paired Wilcoxon; single monkey)), q_FDR=3.108e-05, sig=True
- `dynaplastic_full_vs_wo_lr_ncg`: Δ=-0.0016, 95% CI [-0.0040, 0.0002], Hedges' g=-0.024, p=0.2109 (two-sided (paired Wilcoxon; single monkey)), q_FDR=0.2109, sig=False
- `dynaplastic_full_vs_untrained_random_rnn`: Δ=-0.0056, 95% CI [-0.0077, -0.0035], Hedges' g=-0.081, p=1.896e-07 (two-sided (paired Wilcoxon; single monkey)), q_FDR=2.654e-07, sig=True
- `dynaplastic_full_vs_iaaft_surrogate`: Δ=0.0721, 95% CI [0.0632, 0.0812], Hedges' g=1.312, p=5.664e-28 (two-sided (paired Wilcoxon; single monkey)), q_FDR=3.964e-27, sig=True
### Dataset: mcmaze_000140 (`condition_disjoint`, n=142 neurons, n=1 subjects)
- `dynaplastic_full_vs_ppo_gru`: Δ=-0.0093, 95% CI [-0.0135, -0.0052], Hedges' g=-0.140, p=8.738e-05 (two-sided (paired Wilcoxon; single monkey)), q_FDR=0.0001223, sig=True
- `dynaplastic_full_vs_continual_backprop`: Δ=-0.0097, 95% CI [-0.0138, -0.0057], Hedges' g=-0.146, p=1.474e-05 (two-sided (paired Wilcoxon; single monkey)), q_FDR=3.44e-05, sig=True
- `dynaplastic_full_vs_c_chain`: Δ=-0.0097, 95% CI [-0.0138, -0.0055], Hedges' g=-0.145, p=5.362e-05 (two-sided (paired Wilcoxon; single monkey)), q_FDR=9.383e-05, sig=True
- `dynaplastic_full_vs_fixed_cet`: Δ=-0.0119, 95% CI [-0.0157, -0.0082], Hedges' g=-0.178, p=6.455e-08 (two-sided (paired Wilcoxon; single monkey)), q_FDR=2.259e-07, sig=True
- `dynaplastic_full_vs_wo_lr_ncg`: Δ=-0.0034, 95% CI [-0.0057, -0.0010], Hedges' g=-0.052, p=0.002676 (two-sided (paired Wilcoxon; single monkey)), q_FDR=0.002676, sig=True
- `dynaplastic_full_vs_untrained_random_rnn`: Δ=-0.0091, 95% CI [-0.0133, -0.0050], Hedges' g=-0.137, p=0.000136 (two-sided (paired Wilcoxon; single monkey)), q_FDR=0.0001587, sig=True
- `dynaplastic_full_vs_iaaft_surrogate`: Δ=0.0347, 95% CI [0.0249, 0.0446], Hedges' g=0.625, p=5.048e-09 (two-sided (paired Wilcoxon; single monkey)), q_FDR=3.533e-08, sig=True

## Reproducibility Checklist
- Automated artifact & figure check status: **PASS** (61/61 checks passed).
- Raw logs are stamped with UTC timestamp, seed, SHA-256 config hash, and code provenance.
- Zero fabricated or manually interpolated values appear in figures, tables, or reports.
