# Technical documentation

## 1. Pipeline and data flow

```mermaid
flowchart LR
    A[Raw review text] --> B[clean<br/>strip HTML, lowercase]
    B --> C[tokenize<br/>regex words + punctuation]
    C --> D[negation scope<br/>not good → NOT_good]
    D --> E[stop-word removal]
    E --> F[Porter stemming]
    F --> G[uni + bigrams]
    G --> H[vocabulary lookup<br/>token IDs, OOV dropped]
    H --> I[TF-IDF<br/>sublinear tf · idf · L2 norm]
    I --> J[forward pass<br/>z = b + w·x]
    J --> K[sigmoid → P positive]
    K --> L[BCE loss + L2]
    L --> M[mini-batch SGD update]
    M --> J
    K --> N[evaluation<br/>val: selection · test: final]
    K --> O[inference output<br/>label + probability + explanation]
```

Plain-text version (same flow, mapped to the required end-to-end pipeline):

```
Raw Text ─► Cleaning/Normalization ─► Tokenization ─► Negation + stop-words + stemming
  (prepare_data.py,      (preprocessing.clean)   (preprocessing.tokenize)   (preprocessing.*)
   data/processed)
        ─► Vectorization: n-grams → token IDs → TF-IDF   ─► Model input: sparse vector x ∈ R^50000
           (vectorizer.TfidfVectorizer)
        ─► Forward pass z = b + Σ w_j x_j, p = σ(z)       ─► Prediction / Loss: BCE + L2
           (models.LogisticRegression.logit)                 (models.bce)
        ─► Training & parameter updates: mini-batch SGD   ─► Evaluation: val (selection), test (final)
           (models.LogisticRegression.train_epoch)           (train.py, evaluate.py, metrics.py)
        ─► Inference output: label, P(positive), per-feature contributions
           (inference.SentimentModel, predict.py, app.py)
```

## 2. Repository layout

| Path | Role |
|---|---|
| `config.json` | every setting: seed, split, vectorizer, NB, LR grid, early stopping, evaluation |
| `prepare_data.py` | download, de-duplication, near-duplicate search, splits, dataset statistics |
| `train.py` | vectorizer fit, baselines, LR grid search with early stopping, seed runs, curves |
| `evaluate.py` | single final evaluation on test: metrics, CIs, McNemar, latency, error analysis |
| `ablation.py` | optional preprocessing ablation on validation |
| `predict.py` | command-line inference with explanation |
| `app.py` | desktop demo (tkinter) |
| `sentiment/preprocessing.py` | clean, tokenize, negation, stop-words, stemming |
| `sentiment/porter.py` | Porter (1980) stemmer |
| `sentiment/vectorizer.py` | vocabulary, token IDs, TF-IDF |
| `sentiment/models.py` | majority baseline, Multinomial NB, logistic regression + SGD |
| `sentiment/metrics.py` | confusion matrix, P/R/F1 (per class, macro, weighted), ROC-AUC, PR-AUC, bootstrap CI |
| `sentiment/plots.py` | SVG charts |
| `sentiment/inference.py` | checkpoint loading and prediction explanation |
| `checkpoints/` | trained artefacts (JSON) |
| `results/` | metrics, tables, experiment log, plots |
| `docs/` | dataset card, this file, defense Q&A, requirement map |

## 3. Preprocessing configuration

| Step | Setting | Where |
|---|---|---|
| Cleaning | regex `<[^>]+>` removed, curly quotes → `'`, lowercase | `preprocessing.clean` |
| Tokenizer | regex `[a-z0-9]+(?:'[a-z]+)?\|[.,!?;:]` - words incl. contractions, plus sentence punctuation (punctuation only ends negation scopes, then is dropped) | `preprocessing.tokenize` |
| Negation | words `not no never nor none nobody nothing neither nowhere cannot without hardly barely` and any `*n't`; scope = until next `. , ! ? ; :` | `preprocessing.mark_negation` |
| Stop-words | 120-word list, negations deliberately excluded | `preprocessing.STOPWORDS` |
| Stemming | Porter 1980 | `porter.stem` |
| n-grams | 1-2 (`ngram_max = 2`) | `config.json → vectorizer` |
| Vocabulary | document frequency ≥ 3 in train, top 50,000 by df, ties broken alphabetically | `vectorizer.fit` |
| Weighting | tf = 1 + ln(count); idf = ln((1+N)/(1+df)) + 1; vector L2-normalised | `vectorizer.tfidf` |
| Sequence length / padding / truncation / attention mask | **not applicable** - bag-of-n-grams has no sequence dimension; every review is one 50,000-dim sparse vector, nothing is truncated (mean 127 non-zeros per review) | |

The vectorizer is fit on the **training split only** (vocabulary and idf), then applied
unchanged to validation, test and live input.

## 4. Models

| | Majority | Multinomial Naive Bayes | Logistic regression (proposed) |
|---|---|---|---|
| Input | none | n-gram counts | TF-IDF vector |
| Parameters | 1 | 2 × 50,000 log-likelihoods + 2 priors (closed form) | 50,000 weights + 1 bias (trained) |
| Training | count labels | count n-grams per class, Laplace α = 1 | mini-batch SGD on BCE + L2 |
| Output | constant | σ(log-prior ratio + Σ count·log-likelihood ratio) | σ(b + w·x) |

Output representation: one probability P(positive) ∈ (0, 1); prediction head = linear layer
with one output + sigmoid; decision threshold 0.5 (fixed, not tuned). There are no
pretrained weights and nothing is frozen: all 50,001 parameters are trained from zero.

## 5. Training configuration

| Setting | Value |
|---|---|
| Loss | binary cross-entropy (mean over batch) + (λ/2)‖w‖² |
| Optimizer | mini-batch SGD |
| Batch size | 64 |
| Learning rate | grid {8, 32, 64, 128}; schedule lr_t = lr / (1 + 0.1 · epoch) |
| Bias step | lr × 0.01 (bias input is 1.0 vs ≈ 0.09 for TF-IDF features; see report §6) |
| L2 λ | grid {0, 1e-6, 1e-5} |
| Epochs | max 20, early stopping on validation loss, patience 3 |
| Checkpoint rule | weights of the epoch with the lowest validation loss; across the grid, the run with the lowest such loss |
| Initialisation | zeros (convex objective; the seed only changes mini-batch order) |
| Seeds | 42 for data split and grid search; 1, 2, 3 for run-to-run variability |
| Hardware | Apple M5 CPU, 16 GB RAM, no GPU (logged in `results/train_summary.json`) |

## 6. Reproducing everything

```bash
python3 prepare_data.py   # ~1-10 min depending on network; writes data/processed + results/dataset_stats.json
python3 train.py          # ~10 min on Apple M5; writes checkpoints/ and results/
python3 evaluate.py       # ~1 min; single test-set evaluation
python3 ablation.py       # optional, ~4 min; validation only
python3 predict.py "your review"
python3 app.py
```

Determinism: all randomness goes through `random.Random(seed)` with seeds from
`config.json`; the vocabulary order is deterministic (sorted by df, then alphabetically);
the download is cached in `data/raw/`. Re-running produces the same checkpoints and metrics.
Dependencies: Python ≥ 3.10 standard library only (`requirements.txt`).

## 7. Checkpoints

| File | Content | Size |
|---|---|---|
| `checkpoints/vectorizer.json` | vocabulary (50,000 n-grams, index = token ID), idf, preprocessing flags | ≈ 2.0 MB |
| `checkpoints/logreg_best.json` | **reported model**: weights, bias, hyperparameters, best epoch, run ID | ≈ 0.8 MB |
| `checkpoints/logreg_seed{1,2,3}.json` | same hyperparameters, other seeds (variability only) | ≈ 0.8 MB each |
| `checkpoints/naive_bayes.json` | NB log-likelihood ratios and prior | ≈ 0.7 MB |

Loading:

```python
from sentiment.inference import SentimentModel
m = SentimentModel()                 # reads checkpoints/
label, p = m.predict("Great acting, weak script.")
details = m.explain("Great acting, weak script.")
```

No external model files or downloads are needed for inference. The dataset itself
(≈ 65 MB) is not committed; `prepare_data.py` recreates it.

## 8. Application documentation

* `predict.py "text"`: prints the label, P(positive) and the 8-step explanation
  (cleaned text, tokens, negation, stop-words, stems, token IDs, top w·x terms, logit, sigmoid).
* `predict.py` without arguments: interactive loop.
* `app.py`: tkinter window with the same explanation, a probability bar and three example reviews.
* Python API: `SentimentModel.predict(text) → (label, probability)`,
  `SentimentModel.explain(text) → dict` (steps, features, token IDs, OOV, contributions, logit, probability, NB probability).
