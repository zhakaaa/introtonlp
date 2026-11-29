# Defense speech: IMDB sentiment classifier

**How to use this text**

* The speech is in English, because the defense must be in English. Under each part there is a short Russian note on what the part is about.
* `[Slide N]` means "switch to slide N".
* **⭐ KEY** marks something to say clearly and slowly. The grade depends on it, and the instructor listens for it.
* **⚠️ Q** is a question the instructor is likely to ask right after this part, with a short answer.
* The time budget follows the guidelines: 1 + 1.5 + 2 + 2 + 2 + 1.5 = 10 minutes, about 1,350 words of speech.
* Suggested split for a team of three: Speaker A does parts 1–2, Speaker B parts 3–4, Speaker C parts 5–6. Everyone still has to know the whole project, because questions are individual.

---

## Part 1 · Problem definition (1 min) · slides 1–2

> *По-русски: что за задача, вход, выход, метки и критерии успеха.*

`[Slide 1]`

Hi everyone, we’re [team name]. Our project is a sentiment classifier for movie reviews. You give it the text of a review, and it tells you whether the review is positive or negative, how sure it is, and which words made it decide.

One thing we want to say up front: **⭐ KEY we wrote everything from scratch in plain Python.** The tokenizer, the stemmer, TF-IDF, both models, the training loop and every metric. No scikit-learn, no PyTorch. That way we can explain every single step, and today we will.

`[Slide 2]`

So, the task. It’s **⭐ KEY binary document-level sentiment classification.**

* The **input** is the raw text of one English movie review, any length.
* The **output** is a label, negative or positive, plus a probability between zero and one.
* The **labels** come from the reviewer’s own star rating: four stars or less is negative, seven or more is positive. Neutral reviews aren’t in the dataset.

Who would use this? Anyone who has to sort thousands of reviews or feedback messages by opinion, like a review site or a film distributor.

And **⭐ KEY we fixed our success criteria before we looked at the test set:** macro-F1 of at least 0.88, and a statistically significant win over the Naive Bayes baseline. Spoiler: we hit both.

> **⚠️ Q:** *How are inputs and targets represented?*
> The text becomes a sparse TF-IDF vector with 50,000 dimensions. The target is y = 0 or 1, and the model outputs P(y = 1).

---

## Part 2 · Dataset and preprocessing (1.5 min) · slides 3–4

> *По-русски: откуда данные, сколько, как почищены, как разбиты, как текст обрабатывается.*

`[Slide 3]`

For data we use the standard IMDB benchmark from Maas et al., 2011: **⭐ KEY 50,000 English reviews, exactly half positive, half negative.** We download it in `prepare_data.py`.

The split:

* **Train:** 22,412 reviews.
* **Validation:** 2,490. That’s 10 percent of train, stratified, with seed 42.
* **Test:** 24,676. That’s the official IMDB test set, which we keep held out.

Cleaning:

* There were no empty reviews.
* **⭐ KEY We removed 422 duplicates.** 299 were inside the splits, and 123 were test reviews that also appeared in training.
* We also ran a near-duplicate search with MinHash and found nothing more.

Now leakage, because that’s important. **⭐ KEY Four things keep test information out of training:**

1. IMDB puts train and test reviews on different movies, so the model can’t just memorise titles or actors.
2. We removed the cross-split duplicates.
3. The vocabulary is built only on the training set.
4. Our training script never even loads the test file.

One honest caveat: train and validation can share movies, so validation is a bit optimistic. You’ll see that later.

`[Slide 4]`

Here’s how one review turns into features. Take “I didn’t like it. The acting was great!”

1. **Cleaning** removes the HTML and lowercases the text.
2. **Tokenizing** splits it into words and keeps “didn’t” as one token.
3. **⭐ KEY Negation marking:** every word after “not” or “n’t”, up to the next punctuation mark, gets a NOT_ prefix. So “like” becomes “NOT_like”, and the model learns it as a separate word with its own weight.
4. **Stop-words:** we drop little words like “the” and “was”, but keep the negations.
5. **Porter stemmer**, which we coded from the 1980 paper: “acting” becomes “act”.
6. **Bigrams:** we add word pairs like “act great”.

> **⚠️ Q:** *How did you prevent leakage?*
> Movie-disjoint test set, duplicates removed, vocabulary fit on train only, and test is never loaded during training or model selection.

---

## Part 3 · Model architecture (2 min) · slides 5–6

> *По-русски: как текст становится вектором, что за модель, почему именно она.*

`[Slide 5]`

How does text become model input? We build a vocabulary of the 50,000 most frequent unigrams and bigrams. Each one has to appear in at least three training reviews. A word’s position in that vocabulary is its **token ID.**

Each review then becomes a **TF-IDF vector**:

* **TF** is how often a word appears in this review.
* **IDF** pushes down words that appear in every review anyway.
* Then we scale the vector to length one, so long and short reviews are comparable.

On average, a review has about 127 non-zero entries out of 50,000.

**⭐ KEY Now, people usually ask about padding, truncation and attention masks, and we don’t have any.** That’s on purpose. This is a bag of n-grams, so there’s no sequence. A 20-word review and a 2,000-word review both map to one fixed-size vector, and nothing gets cut off.

`[Slide 6]`

The model itself is **⭐ KEY logistic regression, which is basically one neuron:**

* **z** = bias + weights · x. That’s the forward pass.
* A **sigmoid** turns z into a probability.
* If the probability is 0.5 or more, we say positive.

The loss is **binary cross-entropy**, which punishes confident mistakes hard. There are **⭐ KEY 50,001 trainable parameters**, all trained from zero. No pretrained weights, nothing frozen.

Why this model and not something simpler? Our baseline, Naive Bayes, assumes words are independent and just counts them per class. Logistic regression learns weights that directly separate the classes. It’s also convex, so training is stable, and it’s fully explainable. Why not a Transformer? It would be more accurate, but you can’t build one from scratch in plain Python and explain every line.

We also have a **majority-class baseline**, which always predicts the most common label. That’s our floor.

> **⚠️ Q:** *Which loss and optimizer, and why?*
> Binary cross-entropy, because it’s the negative log-likelihood of a yes/no label and it’s convex here. Mini-batch SGD, because it’s simple and works on sparse data. The update is w ← w − lr · (p − y) · x.

---

## Part 4 · Training and measurements (2 min) · slides 7–9

> *По-русски: настройки обучения, подбор гиперпараметров, кривые обучения, найденная ошибка.*

`[Slide 7]`

The training setup:

* Mini-batch SGD with batch size 64, and a learning rate that shrinks every epoch.
* **⭐ KEY A grid search over 12 combinations:** four learning rates times three L2 strengths.
* Each run goes up to 20 epochs, with **early stopping**: if validation loss doesn’t improve for 3 epochs, we stop.
* **⭐ KEY We keep the weights from the epoch with the lowest validation loss.** That’s our checkpoint rule, and it’s written in `config.json`.

The winner was learning rate 128, no L2, epoch 2. Everything is logged in `experiments.jsonl`, and everything runs on a laptop CPU: under three seconds per epoch, and about nine minutes for all 15 runs.

`[Slide 8]`

These are the learning curves of the selected run.

* The blue training loss keeps going down, from 0.139 to 0.052.
* **⭐ KEY The orange validation loss bottoms out at epoch 2 and then slowly goes up.** That gap is overfitting starting, so early stopping takes epoch 2. That’s the dashed line.
* Underfitting looks different: with learning rate 8, both losses are still high and still falling after 20 epochs.

We also retrained with three other seeds. Test accuracy was 0.9006 plus or minus 0.0006, so the result isn’t a lucky run.

`[Slide 9]`

**⭐ KEY One thing that went wrong, and how we found it.**

In our first grid search, the training loss jumped around: 0.33, then 0.78, then 0.32, then 0.86. We printed the parameters every epoch and saw the bias jumping between minus 3.7 and plus 4.4. On balanced data it should sit near zero.

Here’s why. The bias always gets an input of 1, but each TF-IDF feature is about 0.09. So one shared learning rate was way too big for the bias. We gave the bias a step a hundred times smaller, and the curves became smooth. We kept the broken run in the repo as evidence.

> **⚠️ Q:** *How do you spot over- and underfitting?*
> Overfitting: training loss keeps falling while validation loss goes up. Underfitting: both are still high and still falling.

---

## Part 5 · Results and error analysis (2 min) · slides 10–13

> *По-русски: результаты на тесте, сравнение с бейзлайном, метрики по классам, ошибки модели, абляция.*

`[Slide 10]`

All of these numbers come from **⭐ KEY the held-out test set: 24,676 reviews, evaluated once, after we’d already picked the model.**

| Model | Accuracy |
|---|---|
| Majority class | 50.3% |
| Naive Bayes | 86.0% |
| **Our logistic regression** | **⭐ KEY 89.95%**, macro-F1 0.8995, ROC-AUC 0.965 |

Is that difference real? Yes:

* The 95 percent bootstrap confidence intervals don’t overlap.
* **⭐ KEY McNemar’s test**, on the exact same reviews, gives a p-value around 10 to the minus 77. There are 1,824 reviews only our model gets right, against 858 only Naive Bayes gets right.

The ROC curve also shows our model ranks reviews better at every threshold, not just at 0.5.

`[Slide 11]`

Per class:

* The confusion matrix has **1,204 false positives and 1,275 false negatives**, almost the same. So the model doesn’t lean towards one side.
* Precision, recall and F1 are about 0.90 for both classes.

**⭐ KEY Why these metrics?**

* The classes are 50/50, so accuracy is fair here.
* Macro-F1 would show it if we neglected one class.
* ROC-AUC checks the scores at every threshold.

And honestly, what they don’t tell us: whether the probabilities are calibrated, or how the model does on neutral reviews or other domains.

`[Slide 12]`

Where does it fail?

1. **Label noise.** Some “errors” are glowing reviews with a low star rating, so the label itself is wrong.
2. **Sentiment shift.** “The first ten minutes were really boring… then I started liking it.” The model sees “boring” and votes negative, because it doesn’t read the order of the story.
3. **Sarcasm.**
4. **⭐ KEY The probability actually means something.** When the model is confident, it’s right 98 percent of the time. When it’s near 0.5, it’s basically a coin flip. So uncertain reviews could go to a human.

`[Slide 13]`

Last, an ablation on validation. We switched off one preprocessing step at a time:

* Bigrams give us +1.5 points.
* Negation marking gives +0.6.
* **⭐ KEY Stemming and stop-word removal didn’t help at all.**

We didn’t change the model after that, because we’d already seen the test results, and re-tuning would break the rule of not tuning on test. That’s our first next step.

> **⚠️ Q:** *Precision vs recall vs F1? Macro vs micro vs weighted?*
> Precision: of those we called positive, how many are positive. Recall: of all positives, how many we found. F1 is their harmonic mean. Macro averages the classes equally, weighted averages by class size, and micro equals accuracy here. All three are 0.8995 because the classes are balanced.

---

## Part 6 · Live demo and conclusion (1.5 min) · slides 14–15

> *По-русски: живое демо и выводы. Во время демо проговаривайте, что показывает каждый шаг на экране.*

`[Slide 14]` → switch to `python3 app.py`

Let’s try it live. **⭐ KEY If you have a review you’d like us to test, please give it to us.**

*(Type the review and press Classify.)*

On screen you can see the whole pipeline:

* the cleaned text and the tokens;
* the NOT_ prefixes after negations;
* the stems, then the token IDs;
* **⭐ KEY the forward pass:** the words with the biggest weight-times-TF-IDF contributions, the bias, the logit, and the sigmoid probability at the end.

Prediction takes about a tenth of a millisecond.

*(Backup examples if nobody offers one:)*

1. “One of the best films I’ve seen in years, superb acting.” → clearly positive.
2. “Not bad at all, not a masterpiece either.” → shows negation marking.
3. “Boring start, but I ended up loving it.” → shows the sentiment-shift weakness honestly.

`[Slide 15]`

To wrap up:

* **⭐ KEY A model written from scratch reaches 89.95 percent accuracy on the IMDB test set.** That’s significantly better than Naive Bayes, it runs on a CPU, and every prediction can be explained word by word.
* **Limitations:** it doesn’t really understand word order beyond pairs of words, it can’t catch sarcasm, and it only knows IMDB-style English.
* **Next steps:** drop the two preprocessing steps the ablation showed are useless, widen the learning-rate grid, and try a pretrained Transformer.

All the code, configs, checkpoints and results are in the repository. Thanks for listening, we’re happy to take your questions.

---

## Cheat sheet: numbers to know by heart

| What | Number |
|---|---|
| Dataset | 50,000 IMDB reviews, 50/50 |
| Split | train 22,412 · val 2,490 · test 24,676 |
| Duplicates removed | 422 (98 + 201 + 123) |
| Vocabulary | 50,000 uni+bigrams, df ≥ 3 |
| Parameters | 50,001 |
| Selected model | lr 128, L2 0, epoch 2, val loss 0.232 |
| Test accuracy / macro-F1 / ROC-AUC | 0.8995 / 0.8995 / 0.965 |
| Naive Bayes accuracy | 0.8604 |
| 95% CI (accuracy) | [0.896, 0.903] |
| McNemar | 1,824 vs 858, p ≈ 1.7·10⁻⁷⁷ |
| Confusion matrix | TN 11,060 · FP 1,204 · FN 1,275 · TP 11,137 |
| Seeds 1–3 | 0.9006 ± 0.0006 |
| Speed | 2.7 s per epoch · 0.11 ms per review |

**Where things are in the code**, if the instructor says “show me”:

* data loading: `prepare_data.py`;
* preprocessing: `sentiment/preprocessing.py`;
* TF-IDF: `sentiment/vectorizer.py`;
* model and training loop: `sentiment/models.py → train_epoch`;
* grid search and early stopping: `train.py`;
* metrics: `sentiment/metrics.py`;
* test evaluation: `evaluate.py`;
* configuration: `config.json`.
