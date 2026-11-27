# Movie-review sentiment classifier (pure Python NLP)

Binary sentiment classification of English movie reviews from the **IMDB Large Movie Review
Dataset** (Maas et al., 2011): given the text of a review, predict whether it is **positive**
or **negative** and say how confident the model is and why.

Everything is written from scratch with the Python standard library only: tokenizer, Porter
stemmer, TF-IDF vectorizer, Naive Bayes, logistic regression with a mini-batch SGD training
loop, metrics, plots, and a small desktop demo. No NumPy, scikit-learn or PyTorch, so every
step of the pipeline can be read and explained.

## Results (held-out IMDB test set, n = 24,676)

| Model | Accuracy | Macro-F1 | ROC-AUC |
|---|---|---|---|
| Majority class | 0.5030 | 0.3347 | 0.5000 |
| Multinomial Naive Bayes (baseline) | 0.8604 | 0.8603 | 0.9278 |
| **TF-IDF + logistic regression (proposed)** | **0.8995** | **0.8995** | **0.9649** |

95% bootstrap CI for accuracy: [0.8956, 0.9031]. McNemar vs Naive Bayes p ≈ 1.7e-77. Seeds
1-3: 0.9006 ± 0.0006. Inference 0.11 ms per review on a CPU. Full tables:
[results/results_table.md](results/results_table.md).

![learning curves](results/plots/learning_curves.svg)

## Task

| | |
|---|---|
| Input | raw review text (English, any length) |
| Output | label ∈ {negative, positive} and P(positive) ∈ (0, 1) |
| Labels | IMDB star rating: ≤ 4/10 → negative (0), ≥ 7/10 → positive (1) |
| Intended users | anyone who needs to sort large numbers of reviews or feedback by opinion (e.g. a review site, a film distributor) |
| Success criterion | beat the Naive Bayes baseline on the held-out test set with a statistically significant difference, macro-F1 ≥ 0.88 |

## Setup

Requires Python ≥ 3.10. No packages to install (`requirements.txt` documents this).

```bash
git clone <repository-url>
cd sentiment-classifier
```

## Reproduce the experiments

```bash
python3 prepare_data.py   # 1. download IMDB, de-duplicate, build train/val/test
python3 train.py          # 2. vectorizer + baselines + LR grid search on validation
python3 evaluate.py       # 3. one final evaluation on the held-out test set
python3 ablation.py       #    optional: preprocessing ablation (validation only)
```

All settings live in `config.json` (seed 42). Training never loads the test split.

## Inference

```bash
python3 predict.py "The plot was dull and the acting was not good."
python3 predict.py        # interactive
python3 app.py            # desktop window with step-by-step explanation
```

```python
from sentiment.inference import SentimentModel
model = SentimentModel()
model.predict("Great acting, weak script.")   # ('positive' or 'negative', probability)
```

## Repository structure

```
config.json            all hyperparameters, seeds, split settings
prepare_data.py        data download, cleaning, de-duplication, splits
train.py               training + model selection on validation
evaluate.py            final held-out test evaluation + error analysis
ablation.py            preprocessing ablation (validation)
predict.py, app.py     inference: CLI and desktop demo
sentiment/             library code: preprocessing, porter, vectorizer, models, metrics, plots, inference
checkpoints/           trained model (vectorizer, logistic regression, Naive Bayes) as JSON
results/               metrics JSON, tables, experiment log, plots (SVG)
docs/                  dataset card, technical documentation, defense Q&A, requirement map
REPORT.md              project report
```

## Documentation

* [REPORT.md](REPORT.md) - full project report
* [docs/TECHNICAL.md](docs/TECHNICAL.md) - pipeline diagram, configs, reproducibility, checkpoints, app
* [docs/DATASET_CARD.md](docs/DATASET_CARD.md) - source, licence, labels, cleaning, splits
* [docs/DEFENSE_QA.md](docs/DEFENSE_QA.md) - answers to the individual-assessment questions
* [docs/REQUIREMENTS_MAP.md](docs/REQUIREMENTS_MAP.md) - every guideline requirement → where it is met
* [results/results_table.md](results/results_table.md), [results/error_analysis.md](results/error_analysis.md)

## Data and privacy

The dataset is downloaded by `prepare_data.py` and is not committed (`data/` is git-ignored).
The repository contains no credentials, tokens or private data; the download uses the public
Hugging Face datasets-server API without authentication.
