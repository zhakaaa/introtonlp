# Preprocessing ablation (validation split)

Logistic regression, lr = 128.0, L2 = 0.0, seed 42; validation n = 2490. One step switched off at a time.

| Variant | Vocabulary | Val loss | Val acc | Δ acc vs full | Val macro-F1 |
|---|---|---|---|---|---|
| full pipeline (selected) | 50000 | 0.2321 | 0.9084 | +0.0000 | 0.9084 |
| unigrams only (no bigrams) | 31182 | 0.2568 | 0.8936 | -0.0148 | 0.8936 |
| no negation marking | 50000 | 0.2359 | 0.9024 | -0.0060 | 0.9024 |
| no stemming | 50000 | 0.2266 | 0.9084 | +0.0000 | 0.9084 |
| keep stop-words | 50000 | 0.2195 | 0.9096 | +0.0012 | 0.9096 |

Validation n = 2490, so one review = 0.04 percentage points; differences below ~1 point are within noise (see seed variability in train_summary.json).
