# Requirement map: NLP Project Pitching & Defense Guidelines → this project

Status: ✅ done · ⚠️ partial (explained) · ⬜ team's own action / not done yet · — not applicable

## Required deliverables (header box)

| Requirement | Status | Where |
|---|---|---|
| Project report | ✅ | `REPORT.md` |
| Technical documentation | ✅ | `docs/TECHNICAL.md`, `docs/DATASET_CARD.md` |
| Accessible Git repository | ⚠️ | local git with stage-by-stage commits; pushing to GitHub/GitLab and sharing the link is the team's step |
| Presentation slides | ✅ | 15-slide deck with speaker notes: https://claude.ai/artifact/Un7Mb7SoKCg1evGmamoRWk (private until shared) |
| Reproducible experiment results | ✅ | `config.json` (seeds), `prepare_data.py → train.py → evaluate.py`, `results/` |
| Working demonstration | ✅ | `app.py` (GUI), `predict.py` (CLI) |

## §1 General requirements

| Requirement | Status | Where |
|---|---|---|
| Which language task is solved | ✅ | `REPORT.md §1`, `README.md → Task` |
| What data is used | ✅ | `docs/DATASET_CARD.md`, `REPORT.md §3` |
| How text becomes model input | ✅ | `sentiment/preprocessing.py`, `sentiment/vectorizer.py`, `REPORT.md §4` |
| How the model is trained | ✅ | `sentiment/models.py → LogisticRegression.train_epoch`, `train.py`, `REPORT.md §6` |
| Measurable results from a valid, clearly defined test set | ✅ | `evaluate.py`, `results/results_table.md` (official IMDB test, n = 24,676) |

## §2 Defense structure: content for each part

### 1. Problem definition & NLP task
| Requirement | Status | Where |
|---|---|---|
| Language problem (sentiment classification) | ✅ | `REPORT.md §1` |
| Intended users and expected output | ✅ | `REPORT.md §1`, `README.md → Task` |
| Input, output, labels, success criteria | ✅ | `README.md → Task`; criteria: macro-F1 ≥ 0.88 and significant gain over NB (`REPORT.md §1`) |

### 2. Dataset & text preprocessing
| Requirement | Status | Where |
|---|---|---|
| Source, size, language, domain, collection method | ✅ | `docs/DATASET_CARD.md` (top table + "How the data was collected") |
| Labelling, class distribution, missing data, duplicates, noise | ✅ | `docs/DATASET_CARD.md → Cleaning`, `results/dataset_stats.json`, `results/plots/class_distribution.svg` |
| Train/val/test split and justification | ✅ | `docs/DATASET_CARD.md → Splits` ("Why this split"), `prepare_data.py → stratified_split` |
| Normalization, cleaning, segmentation, stop-words, stemming, task-specific steps | ✅ | `sentiment/preprocessing.py` (`clean`, `tokenize`, `mark_negation`, `remove_stopwords`, `stem`), `sentiment/porter.py` |
| Leakage prevention incl. near-duplicates | ✅ | `prepare_data.py` (`dedupe_within`, exact cross-split check, `near_duplicates` MinHash/LSH); vectorizer fit on train only (`train.py`) |

### 3. Model architecture & design
| Requirement | Status | Where |
|---|---|---|
| Architecture + justification (TF-IDF + classical ML) | ✅ | `REPORT.md §2, §5` |
| Input representation: vocabulary, tokenizer, token IDs | ✅ | `sentiment/vectorizer.py` (`fit`, `token_ids`, `tfidf`); token IDs shown live in `predict.py` / `app.py` |
| Embeddings / attention masks / sequence length / padding / truncation | — | not applicable to bag-of-n-grams; explained in `docs/TECHNICAL.md §3` and `docs/DEFENSE_QA.md` Q4 |
| Main components and information flow | ✅ | `docs/TECHNICAL.md §1` (diagram) |
| Output representation, prediction head, activation, loss | ✅ | `sentiment/models.py` docstring, `REPORT.md §5` (linear + sigmoid, BCE) |
| Trainable parameters, pretrained weights, freezing | ✅ | 50,001 trainable, none pretrained/frozen: `REPORT.md §5`, `results/train_summary.json → parameters` |

### 4. Training & experimental measurements
| Requirement | Status | Where |
|---|---|---|
| Optimizer, LR, batch size, epochs, scheduler, regularization, early stopping | ✅ | `config.json → logistic_regression`, `docs/TECHNICAL.md §5` |
| Training/validation loss curves and metric curves | ✅ | `results/plots/learning_curves.svg`, `val_metric_curves.svg`, `grid_val_loss.svg`; data in `results/history_best.json` |
| Training time, hardware, framework, model size, resource limits | ✅ | `results/train_summary.json` (hardware, timings, sizes, peak memory), `REPORT.md §6` |
| Hyperparameter selection; fixed seeds | ✅ | grid in `config.json`, every run in `results/experiments.jsonl`, rule in `train_summary.json → selection_rule`; seeds 42 / 1-3 |
| Over/underfitting, convergence, class imbalance | ✅ | `REPORT.md §6` (curves, early stopping, bias-oscillation fix, balanced classes) |

### 5. Evaluation, results & error analysis
| Requirement | Status | Where |
|---|---|---|
| Held-out test results with task metrics | ✅ | `results/results_table.md`, `results/test_metrics.json` |
| At least one meaningful baseline | ✅ | majority + Multinomial NB on the same split and vocabulary (`sentiment/models.py`) |
| Confusion matrix / qualitative examples | ✅ | `results/plots/confusion_logreg.svg`, `confusion_naive_bayes.svg`; examples in `results/error_analysis.md` |
| Errors, failure cases, class-wise performance, limitations | ✅ | `results/error_analysis.md` (slices, confident errors), `REPORT.md §8-9` |
| Why the metrics fit and what they do not measure | ✅ | `REPORT.md §7` ("Why these metrics") |

### 6. Live demo & conclusion
| Requirement | Status | Where |
|---|---|---|
| Run on unseen / instructor examples | ✅ | `app.py`, `predict.py "any text"` |
| Show input, preprocessing/tokenization, prediction, confidence | ✅ | 8-step explanation: `sentiment/inference.py → format_explanation` |
| Summary, challenges, limitations, next steps | ✅ | `REPORT.md §9, §11` |

### Required end-to-end pipeline
| Stage | Where |
|---|---|
| Raw text → cleaning/normalization | `preprocessing.clean` |
| Tokenization/vectorization | `preprocessing.tokenize`, `vectorizer.TfidfVectorizer` |
| Model input | sparse dict `{token_id: tfidf}` |
| Forward pass | `LogisticRegression.logit`, `sigmoid` |
| Prediction/loss | `models.bce` |
| Training & parameter updates | `LogisticRegression.train_epoch` |
| Evaluation | `train.py` (validation), `evaluate.py` (test), `sentiment/metrics.py` |
| Inference output | `sentiment/inference.py`, `predict.py`, `app.py` |

## §3 Metrics and measurements

| Requirement | Status | Where |
|---|---|---|
| Accuracy with class balance discussed | ✅ | `results/results_table.md` (50.3% positive), `REPORT.md §7` |
| Precision / recall / F1 per class + macro/micro/weighted | ✅ | `sentiment/metrics.py → classification_report`; table "Class-wise results" in `results/results_table.md` |
| Confusion matrix and error patterns | ✅ | plots + `results/error_analysis.md` |
| ROC-AUC / PR-AUC | ✅ | `metrics.roc_auc`, `metrics.average_precision`; `results/plots/roc_curve.svg`, `pr_curve.svg` |
| NER / generation / LM / retrieval metrics (§3 B, C) | — | not applicable to classification |
| D. Loss plots, validation metric curve, checkpoint rule | ✅ | plots above; rule in `config.json → checkpoint_rule` and `train_summary.json` |
| D. Training time, inference latency, throughput, hardware | ✅ | `train_summary.json`, `test_metrics.json → efficiency` |
| D. Parameter count, peak memory, batch settings | ✅ | `train_summary.json → parameters, peak_python_memory_mb`; batch 64 |
| D. Number of experiments, seeds, variability | ✅ | `results/experiments.jsonl` (12 grid + 3 seed runs + baselines), archived first run in `results/archive/`, ablation (5); test acc 0.9006 ± 0.0006 over seeds |
| Rules: split stated for every metric | ✅ | every results file names its split |
| Rules: headline from test after selection, no tuning on test | ✅ | `train.py` never loads test; ablation done on validation and not used to re-select |
| Rules: implementation, averaging, threshold, normalization stated | ✅ | `sentiment/metrics.py`, threshold 0.5 in `config.json` |
| Rules: never invent results; unrun = "not measured" | ✅ | all numbers come from scripts; calibration is listed as not measured (`REPORT.md §7, §9`) |
| Rules: confidence intervals / run-to-run variation | ✅ | bootstrap 95% CI + McNemar + 3 seeds (`results/results_table.md`) |

## §4 Mandatory experimental evidence

| Requirement | Status | Where |
|---|---|---|
| Dataset summary (count, language, labels, distribution, split sizes) | ✅ | `docs/DATASET_CARD.md`, `results/dataset_stats.json` |
| Model description and rationale | ✅ | `REPORT.md §2, §5` |
| Training config incl. loss, max sequence length, seed | ✅ | `config.json`; max sequence length: none (bag-of-words), stated in `docs/TECHNICAL.md §3` |
| Loss curves + validation metric curves | ✅ | `results/plots/` |
| Results table baseline vs proposed, same split | ✅ | `results/results_table.md` (same format as the template, with real numbers) |
| Error analysis with correct and incorrect examples | ✅ | `results/error_analysis.md` |
| Experiment/checkpoint records identifying the reported model | ✅ | `results/experiments.jsonl` + `checkpoints/logreg_best.json` (run_id, best_epoch, hyperparameters) |

## §5 Deliverables

| Requirement | Status | Where |
|---|---|---|
| A. Problem, objectives, task, intended use | ✅ | `REPORT.md §1` |
| A. Related work / rationale for approach and baseline | ✅ | `REPORT.md §2` |
| A. Dataset sources, licensing, labelling, splits | ✅ | `REPORT.md §3`, `docs/DATASET_CARD.md` |
| A. Preprocessing pipeline; architecture and training | ✅ | `REPORT.md §4-6` |
| A. Setup, hyperparameters, hardware, metrics, results | ✅ | `REPORT.md §6-7` |
| A. Error analysis, limitations, ethics, conclusion | ✅ | `REPORT.md §8-11` |
| B. Pipeline/architecture diagram | ✅ | `docs/TECHNICAL.md §1` |
| B. Dataset card | ✅ | `docs/DATASET_CARD.md` |
| B. Model, vectorizer, preprocessing configs | ✅ | `config.json`, `docs/TECHNICAL.md §3-5` |
| B. Train/eval instructions, dependency versions, reproducibility | ✅ | `docs/TECHNICAL.md §6`, `requirements.txt` |
| B. App documentation | ✅ | `docs/TECHNICAL.md §8` |
| B. Checkpoint loading, large files, external dependencies | ✅ | `docs/TECHNICAL.md §7` |
| C. Latest code, meaningful commit history, clear structure | ⚠️ | commits per stage locally (`git log`); push is the team's step |
| C. README: task, setup, data prep, training, evaluation, inference | ✅ | `README.md` |
| C. Configs and scripts to reproduce | ✅ | `config.json`, `prepare_data.py`, `train.py`, `evaluate.py`, `ablation.py` |
| C. Requirements file with versions | ✅ | `requirements.txt` (Python ≥ 3.10, tested 3.15.2, standard library only) |
| C. Results, plots, metric outputs | ✅ | `results/` |
| C. No private data, credentials or tokens | ✅ | `.gitignore` excludes data; no keys are used anywhere |
| C. Share GitHub/GitLab link before defense | ⬜ | team's step |
| D. Presentation slides | ✅ | problem, dataset, preprocessing, representation, architecture, training config, learning curves, diagnosis, results + baseline, class-wise metrics, error analysis, ablation, demo, conclusion; speaker notes on every slide |

## §6 Individual knowledge assessment

| Requirement | Status | Where |
|---|---|---|
| Every student can explain design, training, metrics, results, implementation | ⚠️ | prepared answers to all 14 example questions: `docs/DEFENSE_QA.md`; each member still has to study them |

## §8 Defense rules (what the project supports)

| Rule | Where it is supported |
|---|---|
| English | all code, docs, UI and results are in English |
| Explain the complete pipeline | `docs/TECHNICAL.md §1`, `REPORT.md` |
| Navigate repo: code, configs, results, checkpoints | `README.md → Repository structure` |
| Metrics traceable to an evaluation script and split | `evaluate.py` → `results/test_metrics.json` (split: test) |
| Distinguish training, validation and test results | `train_summary.json` (validation), `test_metrics.json` (test), learning curves (train vs val) |
| No superiority claims without a fair baseline | NB + majority on the same split; McNemar test |

## §9 Final submission checklist

| Item | Status |
|---|---|
| Project runs and produces expected output | ✅ all four scripts and the GUI were run end to end |
| Repository link shared in the group | ⬜ team |
| Report and technical documentation complete | ✅ |
| Dataset source, size, labels, distribution, splits documented | ✅ |
| Preprocessing and vectorizer settings documented | ✅ |
| Architecture and training configuration available | ✅ |
| Loss curves and metric plots prepared | ✅ |
| Metrics computed on the correct held-out split | ✅ |
| Baseline comparison and error analysis included | ✅ |
| Training and inference instructions reproducible | ✅ |
| Demonstration tested | ✅ (`app.py` and `predict.py` smoke-tested) |
| Every member can explain the full project | ⬜ team (use `docs/DEFENSE_QA.md`) |
