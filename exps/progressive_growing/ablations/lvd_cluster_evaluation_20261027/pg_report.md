# Matched PG cluster-label comparison

Saved cluster-space checkpoint before token reconstruction and native-token fine-tuning. Outer sentence group supplied; padding positions marginalized. Cluster-label PPL is a different target from native-token PPL.

matched_20000:

| Model | Cluster-label PPL | Bits per nonpadding position |
|---|---:|---:|
| uniform | 113.31 | 6.8242 |
| independent | 264.12 | 8.0451 |

Uniform-head model gain over independent label frequencies: 1.2208597955976686 BPT; paired-sentence95% bootstrap interval [1.2109107258198217, 1.2307748360934532].

native_validation_5000:

| Model | Cluster-label PPL | Bits per nonpadding position |
|---|---:|---:|
| uniform | 113.54 | 6.8270 |
| independent | 263.11 | 8.0395 |

Uniform-head model gain over independent label frequencies: 1.212486478354829 BPT; paired-sentence95% bootstrap interval [1.190667344529859, 1.2337855386741368].

The primary sample is the existing20,000 matched diagnostic rows; the secondary sample is the5,000 rows of the reported native-token LVD evaluation. These are historical validation-pool samples. No model or clustering was refitted. All original label hashes or saved centroids are checked. This cluster-space evaluation does not assign cluster IDs to the final raw-token model.

PPL = exp(−Σln p/N); BPT = −Σln p/(N ln2), N=nonpadding positions. Python Decimal60 and math.fsum independently aggregate saved sentence scores; rounding only at display, ties to even.

Strict paired comparisons cover only identical training/evaluation label mappings (183/200 components). Other mappings are descriptive own-label scores and do not identify a progressive-growing effect. Full matched values are in pg_results.json.
