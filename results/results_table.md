# Results on the held-out test split

Split: official IMDB test set after duplicate removal, n = 24676 (12412 positive / 12264 negative). Threshold 0.5. All three models use the same split and the same vocabulary.

| Model / Experiment | Acc | Prec (macro) | Rec (macro) | F1 (macro) | ROC-AUC | Test n |
|---|---|---|---|---|---|---|
| Baseline 0: majority class | 0.5030 | 0.2515 | 0.5000 | 0.3347 | 0.5000 | 24676 |
| Baseline 1: Multinomial Naive Bayes | 0.8604 | 0.8612 | 0.8605 | 0.8603 | 0.9278 | 24676 |
| Proposed: TF-IDF + logistic regression (SGD) | 0.8995 | 0.8995 | 0.8996 | 0.8995 | 0.9649 | 24676 |

95% bootstrap CI (1000 resamples), logistic regression: accuracy [0.8956, 0.9031], macro-F1 [0.8956, 0.9031].
Naive Bayes: accuracy [0.8566, 0.8647].

McNemar test, LogReg vs NB on the same 24676 reviews: LogReg right & NB wrong = 1824, LogReg wrong & NB right = 858, chi² = 347.21, p = 1.7e-77.

Seed variability (seeds [1, 2, 3], same hyperparameters): test accuracy 0.9006 ± 0.0006 (sample std).

## Class-wise results (logistic regression, test)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| negative | 0.8966 | 0.9018 | 0.8992 | 12264 |
| positive | 0.9024 | 0.8973 | 0.8999 | 12412 |

Macro-F1 0.8995 · weighted-F1 0.8995 · micro-F1 = accuracy 0.8995 · PR-AUC (AP) 0.9635
