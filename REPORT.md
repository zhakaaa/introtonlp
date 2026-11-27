# Project report: sentiment classification of IMDB movie reviews

## 1. Problem statement and objectives

**Task.** Document-level binary sentiment classification. Input: the raw text of an English
movie review. Output: a label (negative / positive) and the probability P(positive).

**Intended use.** Automatically sorting large volumes of opinion text (reviews, feedback) by
polarity, e.g. for a review site or a distributor tracking audience reaction, with an
explanation of which words drove each decision.

**Objectives.**
1. Build the complete NLP pipeline from raw text to prediction without ML libraries, so every
   step can be explained.
2. Train a model with a real training loop (loss, optimizer, epochs, early stopping).
3. Compare it fairly against baselines on a held-out test set with task-appropriate metrics.

**Success criteria (set before evaluation).** On the held-out test set: macro-F1 ≥ 0.88 and a
statistically significant improvement over the Naive Bayes baseline (McNemar, α = 0.05).
Both were met (macro-F1 0.8995, p ≈ 1.7 × 10⁻⁷⁷).

## 2. Related work and rationale

* Pang, Lee & Vaithyanathan (2002) showed that bag-of-words classifiers (Naive Bayes, MaxEnt,
  SVM) work well for movie-review polarity, and that marking negation scope helps.
* Maas et al. (2011) introduced the IMDB 50k dataset; bag-of-words baselines there score
  about 88-89% accuracy.
* Wang & Manning (2012) found that Naive Bayes is a strong baseline for sentiment, and that
  discriminative linear models with bigrams usually beat it on longer documents.
* Fine-tuned Transformers (e.g. BERT, Devlin et al. 2019) reach about 94-95% on IMDB but need
  pretrained weights, GPUs and frameworks.

**Choice.** TF-IDF + logistic regression is the standard strong classical model for this task:
it is discriminative (it learns weights that directly separate the classes instead of
modelling word counts per class, as NB does), convex (a unique optimum, so training is stable
and reproducible), fast on a CPU, and fully interpretable: each word's weight can be read off
and shown in the demo. **Baselines:** majority class (the floor) and Multinomial Naive Bayes
(the classical generative model, on the same vocabulary).

## 3. Dataset

Full details are in [docs/DATASET_CARD.md](docs/DATASET_CARD.md).

* **Source:** IMDB Large Movie Review Dataset v1.0 (Maas et al., 2011), via the Hugging Face
  mirror `stanfordnlp/imdb`. Research-use dataset; raw text is not redistributed in this repo.
* **Labels:** reviewer's star rating, ≤ 4 → negative, ≥ 7 → positive (neutral 5-6 excluded).
* **Size and balance:** 50,000 reviews, exactly 50/50. Mean length 240 words (median 180, 95th
  percentile ≈ 620).
* **Cleaning:** no missing texts. 299 exact duplicates inside the official splits and 123 test
  reviews duplicating training reviews were removed. A MinHash/LSH near-duplicate search
  (Jaccard ≥ 0.8) found none further.

| Split | n | positive | negative |
|---|---|---|---|
| train (90% of official train) | 22,412 | 11,223 | 11,189 |
| validation (10% of official train, stratified, seed 42) | 2,490 | 1,247 | 1,243 |
| test (official test, de-duplicated) | 24,676 | 12,412 | 12,264 |

**Leakage prevention.** The test set is the official one, whose movies are disjoint from the
training movies. Duplicates across splits were removed. The vocabulary and idf are fitted on
the training split only. Model selection uses validation only; `train.py` never loads test, and
`evaluate.py` was run once for the reported numbers (re-runs only regenerated plots and
reproduce identical numbers).

## 4. Preprocessing and tokenization

| Step | What it does | Example |
|---|---|---|
| clean | remove HTML tags (`<br />`), normalise quotes, lowercase | `Great!<br />` → `great! ` |
| tokenize | regex: words incl. contractions + sentence punctuation | `didn't like it.` → `didn't, like, it, .` |
| negation scope | after not/no/never/*n't, prefix words with `NOT_` until punctuation | `not, NOT_like, NOT_it, .` |
| stop-words | remove 120 function words; negations are kept | `not, NOT_like` |
| stemming | Porter (1980) | `boring, bored → bore` |
| n-grams | unigrams + bigrams | `not NOT_like` |
| vocabulary | df ≥ 3 in train, top 50,000 | token IDs 0 … 49,999 |
| weighting | (1 + ln tf) · idf, L2-normalised | sparse vector, mean 127 non-zeros |

Bag-of-n-grams has no sequence dimension, so padding, truncation and attention masks do not
apply: every review becomes one 50,000-dimensional sparse vector. N-grams outside the
vocabulary are ignored. On validation, 39.7% of n-gram tokens are out of vocabulary, almost all
of them rare bigrams.

## 5. Model architecture

```
text ─► preprocessing ─► n-grams ─► token IDs ─► TF-IDF x ∈ R^50000
     ─► linear layer z = b + w·x  (50,000 weights + 1 bias)
     ─► sigmoid p = 1/(1+e^-z)  ─► label = [p ≥ 0.5]
```

* **Prediction head:** one linear output + sigmoid. **Loss:** binary cross-entropy,
  L = −[y ln p + (1−y) ln(1−p)], plus an optional L2 term (λ/2)‖w‖².
* **Trainable parameters:** 50,001, all trained from zero. No pretrained weights, nothing frozen.
* **Naive Bayes baseline:** P(c|x) ∝ P(c) ∏ P(token|c)^count, Laplace α = 1; its "training"
  is closed-form counting (0.46 s).

## 6. Training methodology

| Setting | Value |
|---|---|
| Optimizer | mini-batch SGD, batch 64, shuffled every epoch |
| LR schedule | inverse time decay lr_t = lr₀ / (1 + 0.1·epoch) |
| Grid (validation) | lr₀ ∈ {8, 32, 64, 128} × λ ∈ {0, 1e-6, 1e-5} = 12 runs |
| Early stopping | on validation loss, patience 3, max 20 epochs |
| Checkpoint rule | epoch with the lowest validation loss; across the grid, the lowest such loss |
| Seeds | 42 (split + grid); 1, 2, 3 (variability) |
| Implementation | pure Python; L2 decay applied lazily through a global scale factor |

**A problem found and fixed during training.** In the first grid run the training loss
oscillated between epochs (0.33 → 0.78 → 0.32 → 0.86). Tracing the parameters showed that the
bias jumped between −3.7 and +4.4. The bias input is always 1, while TF-IDF features are about
0.09, so with one shared step size the bias was overshooting. Giving the bias a step of
lr × 0.01 removed the oscillation, and both losses then decrease smoothly. The broken run is
kept in `results/archive/` for transparency.

**Selected model:** lr₀ = 128, λ = 0, checkpoint at epoch 2 (validation loss 0.2321,
validation accuracy 0.9084). Several settings reach the same validation loss of about 0.232
(lr 32/64/128 with λ = 0). A larger step only reaches that optimum in fewer epochs, and early
stopping provides the regularisation. Because the selected lr is at the edge of the grid, a
wider grid is listed as future work.

![learning curves](results/plots/learning_curves.svg)

**Over- and underfitting.** Training loss keeps falling (0.139 → 0.052) while validation loss
reaches its minimum at epoch 2 and then rises slightly (0.232 → 0.235). That is the onset of
overfitting, and early stopping keeps the epoch-2 weights. A small learning rate (lr 8)
underfits within 20 epochs: its validation loss is still falling at 0.254
(`results/plots/grid_val_loss.svg`). Classes are balanced, so no re-weighting was needed.

**Run-to-run variability** (same hyperparameters, seeds 1-3, only the batch order changes):
validation accuracy 0.9060 ± 0.0014, test accuracy 0.9006 ± 0.0006.

**Resources.** Apple M5 CPU, 16 GB RAM, no GPU, Python 3.15.2, standard library only. Feature
extraction for train + val takes 8.9 s; one epoch takes about 2.7 s including full train/val
evaluation; the selected run takes 13.6 s; all 15 logistic-regression runs take 523 s in total.
Peak Python memory during training is 633 MB. Model size: 0.77 MB of weights + 2.0 MB of
vocabulary (JSON). Inference latency is 0.11 ms per review end to end, about 8,300 reviews/s.

## 7. Results (held-out test set, n = 24,676)

| Model / Experiment | Acc | Prec (macro) | Rec (macro) | F1 (macro) | ROC-AUC | Test n |
|---|---|---|---|---|---|---|
| Baseline 0: majority class | 0.5030 | 0.2515 | 0.5000 | 0.3347 | 0.5000 | 24,676 |
| Baseline 1: Multinomial Naive Bayes | 0.8604 | 0.8612 | 0.8605 | 0.8603 | 0.9278 | 24,676 |
| **Proposed: TF-IDF + logistic regression** | **0.8995** | **0.8995** | **0.8996** | **0.8995** | **0.9649** | 24,676 |

* 95% bootstrap CI (1,000 resamples): logistic regression accuracy [0.8956, 0.9031], Naive
  Bayes [0.8566, 0.8647]. The intervals do not overlap.
* McNemar test on the same reviews: logistic regression right / NB wrong = 1,824; the reverse
  = 858; χ² = 347.2, p ≈ 1.7 × 10⁻⁷⁷.
* Per class: negative P 0.8966 / R 0.9018 / F1 0.8992; positive P 0.9024 / R 0.8973 /
  F1 0.8999. PR-AUC (average precision) is 0.9635.
* Validation accuracy (0.908) is slightly higher than test accuracy (0.900). This fits the
  caveat that validation can share movies with training, whereas test cannot.

**Why these metrics.** Classes are balanced (50.3% positive), so accuracy is meaningful. Macro
precision, recall and F1 weight both classes equally, and the per-class values show that
neither class is neglected. ROC-AUC and PR-AUC measure the ranking quality of the probability
independently of the 0.5 threshold. **What they do not measure:** calibration of the
probabilities, performance on neutral or mixed reviews (absent from IMDB), other domains
(product reviews, tweets), and sarcasm specifically.

Ablation on validation (`results/ablation.md`): removing bigrams costs 1.5 points of accuracy,
removing negation marking costs 0.6 points. Removing stop-word filtering or stemming did
**not** hurt: validation loss was even slightly lower (0.2195 and 0.2266 vs 0.2321) and
accuracy was equal or +0.1 points, within noise. This means those two steps are not needed for
this model. We did not change the reported pipeline afterwards, because the ablation ran after
the test evaluation and we did not want to re-select using knowledge of the test results. It is
the first item in future work.

## 8. Error analysis

Details and examples are in [results/error_analysis.md](results/error_analysis.md). Confusion
matrix: TN 11,060, FP 1,204, FN 1,275, TP 11,137; the errors are almost symmetric.

* **Label noise.** Several of the most confident "false positives" are clearly positive texts
  ("i found 'strange fruit' to be an excellent movie", "this movie was pure genius"). Because
  labels come from star ratings, a positive text with a low rating counts as an error. Part of
  the remaining error is noise in the data, not in the model.
* **Contrast and concession.** Reviews like "the first ten minutes were really boring … after
  the slow beginning … I started liking it" are labelled positive, but the bag of words is
  dominated by `bore`, `bad`, `slow`. The model cannot tell that the sentiment shifts after
  "but" or "after".
* **Sarcasm and rhetorical questions** ("what is he supposed to be? … what a piece of crap",
  rated positive) defeat a lexical model.
* **Confidence matters.** On reviews with p < 0.1 or p > 0.9 (63% of the test set), accuracy is
  98.1%. On p between 0.4 and 0.6 (6% of the set) it is 52.8%, close to chance. The probability
  is therefore a useful signal for routing uncertain reviews to a human.
* **Slices.** Accuracy is stable across lengths (short 90.3%, medium 89.9%, long 90.0%) and
  with or without negation. Naive Bayes degrades on long reviews (87.9% → 85.5%) because its
  independence assumption over-counts repeated words; logistic regression does not.
* **What the model learned.** The strongest weights are sensible (`excel`, `great`, `perfect`,
  `worst`, `bad`, `wast`, `disappoint`). Rating fragments such as `7 10` and `4 10` (from "7/10")
  are among the top features, because reviewers often state their score in the text.

**How we would investigate a failure:** run `predict.py` on the review, read the w·x table to
see which features dominate, check whether the label agrees with the text (possible noise),
and check whether negation scope or a contrastive "but" was involved.

## 9. Limitations

* Bag-of-n-grams ignores word order beyond bigrams: no long-range negation, no sentiment shift
  across clauses.
* English IMDB only; no neutral class; behaviour on other domains is not measured.
* Probability calibration is not measured; high-learning-rate training gives very confident
  outputs.
* The validation split is not movie-disjoint (the HF copy has no movie IDs).
* The selected learning rate is at the edge of the grid.

## 10. Ethics

The reviews are public and anonymous; no personal data is processed or stored in the
repository. The model can reflect biases in IMDB reviewers' language (e.g. genre or culture
stereotypes associated with words) and should not be used to judge individuals. It is a
screening aid: low-confidence predictions should go to a human.

## 11. Conclusion and next steps

A fully transparent, pure-Python TF-IDF + logistic regression model reaches **89.95% accuracy
and 0.8995 macro-F1** on the held-out IMDB test set (95% CI 89.6-90.3%). It significantly
beats Naive Bayes (86.0%) and the majority baseline (50.3%), and runs at 0.11 ms per review on
a CPU. Next steps: drop stop-word removal and stemming (supported by the ablation) and widen
the learning-rate grid, selecting on validation and evaluating on a fresh split; add
contrast-aware features or move to a pretrained Transformer for context; add a
probability-calibration check.

## References

* Maas, A. et al. (2011). Learning Word Vectors for Sentiment Analysis. ACL.
* Pang, B., Lee, L., Vaithyanathan, S. (2002). Thumbs up? Sentiment Classification using Machine Learning Techniques. EMNLP.
* Wang, S., Manning, C. (2012). Baselines and Bigrams: Simple, Good Sentiment and Topic Classification. ACL.
* Porter, M. F. (1980). An algorithm for suffix stripping. Program 14(3).
* Das, S., Chen, M. (2001). Yahoo! for Amazon: Extracting market sentiment from stock message boards. APFA.
* Devlin, J. et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers. NAACL.
