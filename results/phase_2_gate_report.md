# Phase 2 Gate Report — Algorithms, Parameter Matching & Smoke Test

## Mathematical Note: Smooth-Leaky Derivative Floor
- Exact derivative check revealed the SiLU-based formula $f(x)=\alpha x+(1-\alpha)x\sigma(\beta x)$ dips slightly negative near $\beta x \approx -2.4$ when $\alpha=0.05$ (requiring $\alpha > 0.0908$ for strict positivity everywhere).
- Default implementation uses `variant="softplus"` ($f(x)=\alpha x + (1-\alpha)\beta^-1\text{softplus}(\beta x)$), whose derivative $f'(x)=\alpha+(1-\alpha)\sigma(\beta x) > \alpha > 0$ holds strictly for all $x \in [-100, 100]$. Both variants are implemented and verified by `pytest`.

## Parameter Budget Matching (Target Cognitive = `59,812`, Target Motor = `60,389`)
| Variant | Hidden Size | Parameters | Diff vs Target |
|---|---:|---:|---:|
| `dynaplastic_full` | 96 | 59,812 | +0.000% |
| `wo_dp_cet` | 97 | 59,448 | -0.609% |
| `wo_or_hp` | 96 | 59,812 | +0.000% |
| `wo_lr_ncg` | 97 | 59,384 | -0.716% |
| `ppo_gru` | 99 | 60,196 | +0.642% |
| `continual_backprop` | 99 | 60,196 | +0.642% |
| `l2_init` | 99 | 60,196 | +0.642% |
| `c_chain` | 99 | 60,196 | +0.642% |
| `fixed_cet` | 97 | 59,384 | -0.716% |
| `untrained_random_rnn` | 99 | 60,196 | +0.642% |

- **Continuous Motor SAC baseline:** hidden=`136`, params=`61,750` (`+2.254%` vs motor target).

## 2-Seed CPU Smoke Test (8 rollouts × 64 steps = 512 steps)
- **Cognitive (`PerceptualDecisionMaking-v0`):** seed 0 = `5.358s` (loss `-0.0120` → `-0.0037`, finite=`True`); seed 1 = `5.199s` (loss `-0.0186` → `-0.0097`, finite=`True`).
- **Motor (`Reacher-v4`):** seed 0 = `5.172s` (loss `0.7074` → `0.5043`, finite=`True`); seed 1 = `5.185s` (loss `0.6244` → `0.4656`, finite=`True`).
- **Measured throughput:** `5.28s` / 512 cognitive steps, `5.18s` / 512 motor steps (single worker).

**Gate 2 Status:** PASS (10/10 unit tests in `tests/test_algorithms.py` passed; zero NaNs; parameter matching within ±2.3% including SAC and ±0.72% across all recurrent variants.)
