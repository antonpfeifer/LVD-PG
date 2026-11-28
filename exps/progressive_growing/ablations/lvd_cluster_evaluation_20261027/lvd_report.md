# Non-PG LVD cluster-label evaluation

Saved cluster-space checkpoint before token reconstruction and native-token fine-tuning. Outer sentence group supplied; padding positions marginalized. Cluster-label PPL is a different target from native-token PPL.

matched_20000:

| Model | Cluster-label PPL | Bits per nonpadding position |
|---|---:|---:|
| uniform | 132.96 | 7.0549 |
| training_head_frequency | 132.84 | 7.0536 |
| independent | 264.42 | 8.0467 |
| label_uniform | 800.00 | 9.6439 |

Uniform-head model gain over independent label frequencies: 0.9917669927091844 BPT; paired-sentence95% bootstrap interval [0.9831005606119744, 1.0004338391148693].

native_validation_5000:

| Model | Cluster-label PPL | Bits per nonpadding position |
|---|---:|---:|
| uniform | 133.61 | 7.0619 |
| training_head_frequency | 133.49 | 7.0606 |
| independent | 263.78 | 8.0432 |
| label_uniform | 800.00 | 9.6439 |

Uniform-head model gain over independent label frequencies: 0.9813310421999277 BPT; paired-sentence95% bootstrap interval [0.9618970542950943, 1.000214803198367].

The primary sample is the existing20,000 matched diagnostic rows; the secondary sample is the5,000 rows of the reported native-token LVD evaluation. These are historical validation-pool samples. No model or clustering was refitted. All original label hashes or saved centroids are checked. This cluster-space evaluation does not assign cluster IDs to the final raw-token model.

PPL = exp(−Σln p/N); BPT = −Σln p/(N ln2), N=nonpadding positions. Python Decimal60 and math.fsum independently aggregate saved sentence scores; rounding only at display, ties to even.
