# Individual assessment: prepared answers

Short answers to the example questions in the guidelines (§6). Each answer points to the code
or result file that backs it up.

**1. What is the task; how are inputs and targets represented?**
Binary sentiment classification of English IMDB reviews. Input: raw text → preprocessed
uni+bigrams → a 50,000-dim sparse TF-IDF vector (`sentiment/vectorizer.py`). Target: y ∈ {0, 1}
(0 = negative, rating ≤ 4; 1 = positive, rating ≥ 7). The model outputs P(y = 1).

**2. How was the dataset collected, labelled, cleaned, split?**
Maas et al. (2011) collected IMDb reviews (≤ 30 per movie) and labelled them from the star
rating. We downloaded the official 25k/25k split, removed 299 internal duplicates and 123 test
reviews duplicating training reviews, searched for near-duplicates with MinHash (none found),
and split 10% of train into validation, stratified with seed 42 (`prepare_data.py`,
`docs/DATASET_CARD.md`).

**3. How did you prevent leakage between train/val/test?**
(a) Official test movies are disjoint from train movies. (b) Exact and near-duplicates across
splits were removed. (c) The vocabulary and idf are fitted on train only. (d) Hyperparameters
and the checkpoint are chosen on validation; `train.py` never loads test. (e) The test set was
evaluated once by `evaluate.py`. Caveat: validation can share movies with train.

**4. What does your tokenizer do? Token IDs, padding, truncation, attention masks.**
A regex tokenizer keeps words (including contractions such as `didn't`) and sentence
punctuation. Punctuation only closes a negation scope and is then dropped. After negation
marking, stop-word removal and Porter stemming, each n-gram is looked up in the vocabulary;
its index is the token ID (0-49,999). Unknown n-grams are dropped. Padding, truncation and
attention masks are **not needed**: a bag-of-n-grams has no sequence dimension, so a review
of any length becomes one fixed-size sparse vector and nothing is truncated.

**5. Explain the architecture and its main components.**
Preprocessing → TF-IDF vectorizer → one linear layer z = b + Σ w_j x_j (50,000 weights + bias)
→ sigmoid → threshold 0.5. Loss: binary cross-entropy. This is logistic regression, i.e. a
single-neuron network (`sentiment/models.py`).

**6. Why this architecture instead of a simpler baseline?**
The simpler baseline (Naive Bayes) models word counts per class and assumes independent
words, so correlated or repeated words are over-counted. Logistic regression learns weights
that directly minimise classification loss, so it handles correlated features. The result is
+3.9 points of accuracy on test (89.95% vs 86.04%), McNemar p ≈ 1.7e-77. It is still convex,
CPU-fast and interpretable. A Transformer would be more accurate but cannot be built or
explained from scratch in pure Python.

**7. Which loss and optimizer, and why?**
Binary cross-entropy: the negative log-likelihood of a Bernoulli label, convex for logistic
regression, and it penalises confident mistakes heavily. The optimizer is mini-batch SGD (batch
64) with inverse-time LR decay and an optional L2 penalty. It is simple, works on sparse data,
and every update can be written out by hand: w ← w − lr·(p − y)·x. The bias uses lr × 0.01
because its input is 1.0 versus ≈ 0.09 for features; with the same step it oscillated (report §6).

**8. What do the learning curves show? How do you spot over/underfitting?**
`results/plots/learning_curves.svg`: training loss keeps falling (0.139 → 0.052), validation
loss is lowest at epoch 2 (0.232) and then creeps up, which marks the start of overfitting.
Early stopping keeps epoch 2. Underfitting shows as both losses still high and falling:
lr = 8 is still improving after 20 epochs (`grid_val_loss.svg`).

**9. Precision vs recall vs F1?**
Precision = TP / (TP + FP): of the reviews called positive, how many are positive. Recall =
TP / (TP + FN): of the truly positive reviews, how many were found. F1 is their harmonic mean;
it is high only if both are high. Test, positive class: P 0.902, R 0.897, F1 0.900.

**10. Why macro/micro/weighted F1? What does the confusion matrix reveal?**
Macro averages the per-class F1 equally, so a neglected class would show up. Weighted averages
by class size. Micro pools all decisions and equals accuracy for single-label classification.
With balanced classes all three are ≈ 0.8995. The confusion matrix (TN 11,060, FP 1,204,
FN 1,275, TP 11,137) shows symmetric errors: the model is not biased toward one class.

**11. Which checkpoint was selected, and how was the test set kept out of selection?**
`checkpoints/logreg_best.json`: lr 128, L2 0, epoch 2, chosen by the lowest validation loss
over 12 grid runs × epochs (`results/train_summary.json`, `results/experiments.jsonl`). The
test split is loaded only in `evaluate.py`, after selection.

**12. Training time, hardware, inference latency?**
Apple M5 CPU, 16 GB RAM, no GPU, pure Python 3.15. Selected run 13.6 s (≈ 2.7 s/epoch);
all 15 LR runs 523 s; NB 0.46 s; peak memory 633 MB. Inference 0.11 ms per review,
≈ 8,300 reviews/s (`results/test_metrics.json → efficiency`).

**13. Show where training config, evaluation code and checkpoint are defined.**
Config: `config.json`. Training loop: `sentiment/models.py → LogisticRegression.train_epoch`,
driven by `train.py → train_logreg`. Metrics: `sentiment/metrics.py`. Evaluation:
`evaluate.py`. Checkpoint: `checkpoints/logreg_best.json` + `checkpoints/vectorizer.json`,
loaded by `sentiment/inference.py`.

**14. Give a model failure and how you would investigate it.**
test_15074, a positive review: "the first ten minutes were really boring … after the slow
beginning … I started liking it", predicted P(positive) = 0.006. `predict.py` shows that
`bore` (−0.94) and `bad` (−0.70) dominate. The cause is a sentiment shift that a bag of words
cannot model. To investigate: check the label (not noise here), test variants (remove the
first sentence → does the prediction flip?), and count how often errors contain
"but/after/however". A fix would be clause-weighted or contextual features (a Transformer).

## Extra questions worth preparing

* **Why TF-IDF and not raw counts?** idf down-weights words that appear everywhere, sublinear
  tf stops one repeated word from dominating, and L2 normalisation makes long and short reviews
  comparable.
* **Why is accuracy acceptable here?** The classes are 50/50, and per-class P/R/F1 plus ROC-AUC
  are reported too.
* **Why `7 10` among the top features?** Reviewers write "7/10" in the text; the score is a
  legitimate part of the input, but it shows the model uses explicit ratings when present.
* **Is the difference real?** The bootstrap CIs do not overlap and McNemar p ≈ 1.7e-77, on the
  same 24,676 test reviews.
* **What did the ablation show?** Bigrams +1.5 points and negation +0.6 points help;
  stop-word removal and stemming did not help (`results/ablation.md`).
