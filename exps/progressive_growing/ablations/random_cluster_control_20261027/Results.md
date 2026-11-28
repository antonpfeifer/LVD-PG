# Random initialization versus LVD on fixed token-cluster targets

Same teacher-derived outer groups, token-cluster labels, and fixed LVD graph. Not a fully teacher-free control.

## matched_20000

| Arm | Cluster PPL | BPT |
|---|---:|---:|
| Random, seed 20261027 | 133.26 | 7.0580 |
| Random, seed 20271027 | 133.51 | 7.0608 |
| Random, seed 20281027 | 133.35 | 7.0591 |
| lvd | 132.96 | 7.0549 |
| independent | 264.42 | 8.0467 |
| label_uniform | 800.00 | 9.6439 |

## native_validation_5000

| Arm | Cluster PPL | BPT |
|---|---:|---:|
| Random, seed 20261027 | 133.94 | 7.0654 |
| Random, seed 20271027 | 133.80 | 7.0640 |
| Random, seed 20281027 | 134.03 | 7.0664 |
| lvd | 133.61 | 7.0619 |
| independent | 263.78 | 8.0432 |
| label_uniform | 800.00 | 9.6439 |

Final epoch per seed; no best-seed selection. All heads marginalized uniformly; original outer sentence group supplied; padding marginalized and excluded. These are historical validation-pool diagnostics, not untouched test results. PPL=exp(-sum LL/N); BPT=-sum LL/(N ln2). Decimal60; only display rounded, nearest ties-to-even. See results.json for full precision and paired-sentence uncertainty, which does not account for article or training-seed dependence.
