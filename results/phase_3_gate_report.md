# Phase 3 Gate Report — Multi-Seed Continual RL & Delayed Credit Assignment

- **Total Wall-Clock Time:** `5.45s` (8 parallel CPU workers, 1 thread/worker)
- **Shared Best Learning Rate (validation sweep):** `0.0003`
- **Seeds per algorithm per task:** `n = 10`
- **Bootstrap replicates:** `50000` (`2000` PoI)

## Combined 6-Task `rliable` Results (Normalized [0, 1] per task)
| Algorithm | IQM [95% CI] | Optimality Gap [95% CI] | Bottom-10% Mean |
|---|---:|---:|---:|
| `fixed_cet` | 0.5360 [0.4865, 0.5902] | 0.4577 [0.4093, 0.5054] | 0.1490 |
| `untrained_random_rnn` | 0.5131 [0.4483, 0.5687] | 0.5064 [0.4561, 0.5572] | 0.0666 |
| `wo_dp_cet` | 0.4844 [0.4292, 0.5394] | 0.5341 [0.4837, 0.5840] | 0.0544 |
| `ppo_gru` | 0.4755 [0.4039, 0.5391] | 0.5393 [0.4817, 0.5969] | 0.0475 |
| `dynaplastic_full` | 0.4744 [0.4286, 0.5311] | 0.5156 [0.4716, 0.5598] | 0.0638 |
| `wo_or_hp` | 0.4632 [0.4125, 0.5135] | 0.5355 [0.4937, 0.5765] | 0.1339 |
| `l2_init` | 0.4627 [0.4125, 0.5211] | 0.5319 [0.4707, 0.5919] | 0.0284 |
| `wo_lr_ncg` | 0.4579 [0.4083, 0.5099] | 0.5429 [0.4992, 0.5866] | 0.0974 |
| `c_chain` | 0.4574 [0.4141, 0.5048] | 0.5395 [0.4937, 0.5844] | 0.1056 |
| `continual_backprop` | 0.4278 [0.3750, 0.4845] | 0.5793 [0.5277, 0.6309] | 0.0081 |

## Pairwise Probability of Improvement P(DynaPlastic-RL > X)
| Comparison | PoI [95% CI] | CI > 0.5 |
|---|---:|---|
| `dynaplastic_full_vs_continual_backprop` | 0.6033 [0.5000, 0.7050] | False |
| `dynaplastic_full_vs_wo_or_hp` | 0.5550 [0.4492, 0.6608] | False |
| `dynaplastic_full_vs_ppo_gru` | 0.5542 [0.4558, 0.6550] | False |
| `dynaplastic_full_vs_wo_dp_cet` | 0.5450 [0.4433, 0.6508] | False |
| `dynaplastic_full_vs_c_chain` | 0.5392 [0.4350, 0.6400] | False |
| `dynaplastic_full_vs_l2_init` | 0.5358 [0.4367, 0.6317] | False |
| `dynaplastic_full_vs_wo_lr_ncg` | 0.5142 [0.4125, 0.6117] | False |
| `dynaplastic_full_vs_untrained_random_rnn` | 0.4867 [0.3825, 0.5850] | False |
| `dynaplastic_full_vs_fixed_cet` | 0.4300 [0.3342, 0.5250] | False |

## Motor Suite Plasticity Score & Zero-Shot Transfer Gap (`ΔGAP_e`)
| Algorithm | Plasticity Score | Zero-Shot ΔGAP_e (mean ± SD) |
|---|---:|---:|
| `dynaplastic_full` | 0.5071 | -1.252 ± 3.803 |
| `wo_dp_cet` | 0.5055 | -0.856 ± 2.014 |
| `wo_or_hp` | 0.5015 | -2.435 ± 2.862 |
| `wo_lr_ncg` | 0.5052 | 0.728 ± 3.748 |
| `ppo_gru` | 0.5030 | -2.750 ± 3.575 |
| `continual_backprop` | 0.5030 | -2.242 ± 4.089 |
| `l2_init` | 0.5030 | -2.735 ± 3.491 |
| `c_chain` | 0.5043 | -2.890 ± 3.848 |
| `fixed_cet` | 0.5050 | -3.195 ± 3.036 |
| `untrained_random_rnn` | 0.5090 | -1.913 ± 1.549 |
| `sac` | 0.4983 | -1.623 ± 1.737 |

## Optimization Readiness vs. Effective Rank (`n = 560` runs)
- **Readiness vs. Failed Recovery Rate:** Spearman ρ = `0.0349`, p = `0.4097`
- **Effective Rank vs. Failed Recovery Rate:** Spearman ρ = `-0.3609`, p = `1.128e-18`
- **Readiness vs. Recovery Episodes:** Spearman ρ = `-0.0095`, p = `0.8222`
- **Effective Rank vs. Recovery Episodes:** Spearman ρ = `-0.5101`, p = `2.024e-38`

**Gate 3 Status:** Complete — raw logs and JSON artifacts stored in `results/metrics/`. Any non-significant or null finding above is reported verbatim.
