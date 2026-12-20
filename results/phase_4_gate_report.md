# Phase 4 Gate Report — 4-Axis Causal & Dynamical Brain-AI Alignment

## Dataset: `ibl_brainwide_subset` (`animal_disjoint`, n=32 neurons, n=12 subjects, valid=1440)
- **Spearman-Brown upper noise ceiling r:** `0.3239` (mean SB r = `0.2347`)

| Model | Mean r | Norm. r | Partial RSA | DSA Sim | Subj Var | Task Var | Post-LEACE Task Var |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dynaplastic_full` | -0.1276 | -0.3939 | -0.0112 | 0.8325 | 0.1928 | 0.4537 | 0.0195 |
| `ppo_gru` | -0.1262 | -0.3897 | -0.0144 | 0.8405 | 0.2098 | 0.4346 | 0.0322 |
| `continual_backprop` | -0.1338 | -0.4130 | -0.0111 | 0.8259 | 0.2088 | 0.4292 | 0.0300 |
| `c_chain` | -0.1268 | -0.3916 | -0.0114 | 0.8395 | 0.2087 | 0.4283 | 0.0315 |
| `fixed_cet` | -0.1360 | -0.4200 | -0.0086 | 0.8454 | 0.1863 | 0.4832 | 0.0313 |
| `wo_lr_ncg` | -0.1342 | -0.4143 | -0.0303 | 0.8218 | 0.1841 | 0.4903 | 0.0171 |
| `untrained_random_rnn` | -0.1261 | -0.3893 | -0.0120 | 0.8408 | 0.2120 | 0.4413 | 0.0324 |
| `iaaft_surrogate` | -0.0258 | -0.0797 | 0.0964 | 0.8971 | 0.1623 | 0.0290 | 0.0138 |

### Null-Control Verdicts
- `beats_untrained_random_rnn`: predictivity Δ=`-0.0046` (beats=`False`, FDR sig=`False`), partial RSA Δ=`+0.0008` (beats=`True`), DSA Δ=`-0.0083` (beats=`False`)
- `beats_iaaft_surrogate`: predictivity Δ=`-0.3141` (beats=`False`, FDR sig=`False`), partial RSA Δ=`-0.1076` (beats=`False`), DSA Δ=`-0.0646` (beats=`False`)

### Hierarchical / Paired Stats vs `dynaplastic_full` (BH-FDR)
- `dynaplastic_full_vs_ppo_gru`: Δ=`-0.0014`, 95% CI `[-0.0186, 0.0147]`, Hedges' g=`-0.008`, p=`0.8803`, q_FDR=`0.9433`, sig=`False`
- `dynaplastic_full_vs_continual_backprop`: Δ=`+0.0062`, 95% CI `[-0.0107, 0.0224]`, Hedges' g=`0.035`, p=`0.4548`, q_FDR=`0.7972`, sig=`False`
- `dynaplastic_full_vs_c_chain`: Δ=`-0.0007`, 95% CI `[-0.0176, 0.0148]`, Hedges' g=`-0.004`, p=`0.9433`, q_FDR=`0.9433`, sig=`False`
- `dynaplastic_full_vs_fixed_cet`: Δ=`+0.0084`, 95% CI `[-0.0105, 0.0279]`, Hedges' g=`0.048`, p=`0.379`, q_FDR=`0.7972`, sig=`False`
- `dynaplastic_full_vs_wo_lr_ncg`: Δ=`+0.0066`, 95% CI `[-0.0115, 0.0229]`, Hedges' g=`0.040`, p=`0.4556`, q_FDR=`0.7972`, sig=`False`
- `dynaplastic_full_vs_untrained_random_rnn`: Δ=`-0.0015`, 95% CI `[-0.0189, 0.0151]`, Hedges' g=`-0.008`, p=`0.8753`, q_FDR=`0.9433`, sig=`False`
- `dynaplastic_full_vs_iaaft_surrogate`: Δ=`-0.1018`, 95% CI `[-0.2042, -0.0161]`, Hedges' g=`-0.507`, p=`0.013`, q_FDR=`0.09099`, sig=`False`

## Dataset: `mcmaze_000128` (`condition_disjoint`, n=182 neurons, n=1 subjects, valid=5000)
- **Spearman-Brown upper noise ceiling r:** `0.5624` (mean SB r = `0.4109`)

| Model | Mean r | Norm. r | Partial RSA | DSA Sim | Subj Var | Task Var | Post-LEACE Task Var |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dynaplastic_full` | 0.0901 | 0.1602 | -0.0171 | 0.5025 | 0.0000 | 0.3537 | 0.3537 |
| `ppo_gru` | 0.0957 | 0.1702 | 0.0094 | 0.5022 | 0.0000 | 0.3191 | 0.3191 |
| `continual_backprop` | 0.0958 | 0.1704 | 0.0123 | 0.5021 | 0.0000 | 0.3188 | 0.3188 |
| `c_chain` | 0.0957 | 0.1702 | 0.0134 | 0.5021 | 0.0000 | 0.3181 | 0.3181 |
| `fixed_cet` | 0.0943 | 0.1677 | 0.0177 | 0.5025 | 0.0000 | 0.3620 | 0.3620 |
| `wo_lr_ncg` | 0.0917 | 0.1630 | -0.0068 | 0.4972 | 0.0000 | 0.3806 | 0.3806 |
| `untrained_random_rnn` | 0.0957 | 0.1701 | 0.0096 | 0.5019 | 0.0000 | 0.3209 | 0.3209 |
| `iaaft_surrogate` | 0.0180 | 0.0320 | 0.0163 | 0.4984 | 0.0000 | 0.0656 | 0.0656 |

### Null-Control Verdicts
- `beats_untrained_random_rnn`: predictivity Δ=`-0.0099` (beats=`False`, FDR sig=`True`), partial RSA Δ=`-0.0266` (beats=`False`), DSA Δ=`+0.0006` (beats=`True`)
- `beats_iaaft_surrogate`: predictivity Δ=`+0.1281` (beats=`True`, FDR sig=`True`), partial RSA Δ=`-0.0334` (beats=`False`), DSA Δ=`+0.0041` (beats=`True`)

### Hierarchical / Paired Stats vs `dynaplastic_full` (BH-FDR)
- `dynaplastic_full_vs_ppo_gru`: Δ=`-0.0056`, 95% CI `[-0.0077, -0.0035]`, Hedges' g=`-0.081`, p=`1.163e-07`, q_FDR=`2.035e-07`, sig=`True`
- `dynaplastic_full_vs_continual_backprop`: Δ=`-0.0057`, 95% CI `[-0.0077, -0.0038]`, Hedges' g=`-0.083`, p=`1.978e-08`, q_FDR=`6.921e-08`, sig=`True`
- `dynaplastic_full_vs_c_chain`: Δ=`-0.0056`, 95% CI `[-0.0078, -0.0035]`, Hedges' g=`-0.081`, p=`9.012e-08`, q_FDR=`2.035e-07`, sig=`True`
- `dynaplastic_full_vs_fixed_cet`: Δ=`-0.0043`, 95% CI `[-0.0062, -0.0024]`, Hedges' g=`-0.061`, p=`2.664e-05`, q_FDR=`3.108e-05`, sig=`True`
- `dynaplastic_full_vs_wo_lr_ncg`: Δ=`-0.0016`, 95% CI `[-0.0040, 0.0002]`, Hedges' g=`-0.024`, p=`0.2109`, q_FDR=`0.2109`, sig=`False`
- `dynaplastic_full_vs_untrained_random_rnn`: Δ=`-0.0056`, 95% CI `[-0.0077, -0.0035]`, Hedges' g=`-0.081`, p=`1.896e-07`, q_FDR=`2.654e-07`, sig=`True`
- `dynaplastic_full_vs_iaaft_surrogate`: Δ=`+0.0721`, 95% CI `[0.0632, 0.0812]`, Hedges' g=`1.312`, p=`5.664e-28`, q_FDR=`3.964e-27`, sig=`True`

## Dataset: `mcmaze_000140` (`condition_disjoint`, n=142 neurons, n=1 subjects, valid=1875)
- **Spearman-Brown upper noise ceiling r:** `0.6363` (mean SB r = `0.5352`)

| Model | Mean r | Norm. r | Partial RSA | DSA Sim | Subj Var | Task Var | Post-LEACE Task Var |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dynaplastic_full` | 0.0550 | 0.0865 | 0.0130 | 0.4372 | 0.0000 | 0.3581 | 0.3581 |
| `ppo_gru` | 0.0644 | 0.1011 | 0.0024 | 0.4350 | 0.0000 | 0.3275 | 0.3275 |
| `continual_backprop` | 0.0648 | 0.1018 | -0.0008 | 0.4368 | 0.0000 | 0.3296 | 0.3296 |
| `c_chain` | 0.0647 | 0.1016 | -0.0044 | 0.4354 | 0.0000 | 0.3285 | 0.3285 |
| `fixed_cet` | 0.0669 | 0.1052 | 0.0223 | 0.4377 | 0.0000 | 0.3659 | 0.3659 |
| `wo_lr_ncg` | 0.0584 | 0.0917 | 0.0222 | 0.4367 | 0.0000 | 0.3906 | 0.3906 |
| `untrained_random_rnn` | 0.0641 | 0.1008 | 0.0035 | 0.4352 | 0.0000 | 0.3294 | 0.3294 |
| `iaaft_surrogate` | 0.0203 | 0.0320 | -0.0127 | 0.4302 | 0.0000 | 0.0431 | 0.0431 |

### Null-Control Verdicts
- `beats_untrained_random_rnn`: predictivity Δ=`-0.0143` (beats=`False`, FDR sig=`True`), partial RSA Δ=`+0.0095` (beats=`True`), DSA Δ=`+0.0020` (beats=`True`)
- `beats_iaaft_surrogate`: predictivity Δ=`+0.0545` (beats=`True`, FDR sig=`True`), partial RSA Δ=`+0.0258` (beats=`True`), DSA Δ=`+0.0070` (beats=`True`)

### Hierarchical / Paired Stats vs `dynaplastic_full` (BH-FDR)
- `dynaplastic_full_vs_ppo_gru`: Δ=`-0.0093`, 95% CI `[-0.0135, -0.0052]`, Hedges' g=`-0.140`, p=`8.738e-05`, q_FDR=`0.0001223`, sig=`True`
- `dynaplastic_full_vs_continual_backprop`: Δ=`-0.0097`, 95% CI `[-0.0138, -0.0057]`, Hedges' g=`-0.146`, p=`1.474e-05`, q_FDR=`3.44e-05`, sig=`True`
- `dynaplastic_full_vs_c_chain`: Δ=`-0.0097`, 95% CI `[-0.0138, -0.0055]`, Hedges' g=`-0.145`, p=`5.362e-05`, q_FDR=`9.383e-05`, sig=`True`
- `dynaplastic_full_vs_fixed_cet`: Δ=`-0.0119`, 95% CI `[-0.0157, -0.0082]`, Hedges' g=`-0.178`, p=`6.455e-08`, q_FDR=`2.259e-07`, sig=`True`
- `dynaplastic_full_vs_wo_lr_ncg`: Δ=`-0.0034`, 95% CI `[-0.0057, -0.0010]`, Hedges' g=`-0.052`, p=`0.002676`, q_FDR=`0.002676`, sig=`True`
- `dynaplastic_full_vs_untrained_random_rnn`: Δ=`-0.0091`, 95% CI `[-0.0133, -0.0050]`, Hedges' g=`-0.137`, p=`0.000136`, q_FDR=`0.0001587`, sig=`True`
- `dynaplastic_full_vs_iaaft_surrogate`: Δ=`+0.0347`, 95% CI `[0.0249, 0.0446]`, Hedges' g=`0.625`, p=`5.048e-09`, q_FDR=`3.533e-08`, sig=`True`

## Axis 3: Causal In-Silico Lesioning & Counterfactual Control
- **Counterfactual control slope:** `0.9679` (R²=`0.9973`, p=`5.405e-40`)
- **neuromod_context (switch return):** 0%→0.450, 25%→0.325, 50%→0.075, 75%→0.575, 100%→0.575
- **top_recurrent (switch return):** 0%→0.325, 25%→0.438, 50%→0.300, 75%→0.038, 100%→0.525
- **random_recurrent (switch return):** 0%→0.575, 25%→0.200, 50%→0.438, 75%→0.200, 100%→0.562
