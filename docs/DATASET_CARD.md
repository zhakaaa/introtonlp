# Dataset card: IMDB Large Movie Review Dataset v1.0

| Field | Value |
|---|---|
| Name | Large Movie Review Dataset v1.0 ("IMDB") |
| Authors | Maas, Daly, Pham, Huang, Ng, Potts, *Learning Word Vectors for Sentiment Analysis*, ACL 2011 |
| Original URL | https://ai.stanford.edu/~amaas/data/sentiment/ |
| Copy used here | Hugging Face mirror `stanfordnlp/imdb`, config `plain_text` (same official 25k/25k split), fetched by `prepare_data.py` through the Hugging Face datasets-server JSON API |
| Language / domain | English · user-written movie reviews from IMDb.com |
| Task | binary document-level sentiment classification |
| Licence / usage | released by the authors for research use; the reviews remain the property of their authors / IMDb. We redistribute no raw text in the repository (`data/` is git-ignored) and quote only short excerpts in the error analysis. |
| Personal data | reviews are public and anonymous in the dataset (no user names or IDs) |

## How the data was collected and labelled (by the dataset authors)

* At most 30 reviews per movie, so that no single movie dominates.
* Labels come from the reviewer's own star rating, not from annotators:
  rating **≤ 4 / 10 → negative (0)**, rating **≥ 7 / 10 → positive (1)**.
  Neutral reviews (5-6) were excluded, so the task is "clearly positive vs clearly negative".
* Train and test reviews come from **disjoint sets of movies**, which prevents a model
  from scoring well just by memorising movie titles, actors or plot details.

## Label definitions

| Label | Value | Definition |
|---|---|---|
| negative | 0 | reviewer gave 1-4 stars out of 10 |
| positive | 1 | reviewer gave 7-10 stars out of 10 |

## Cleaning done in this project (`prepare_data.py`)

| Check | Result |
|---|---|
| Missing / empty texts | 0 |
| Exact duplicates inside official train (lowercased, non-alphanumerics stripped) | 98 removed |
| Exact duplicates inside official test | 201 removed |
| Test reviews duplicating a train/val review | 123 removed from test |
| Val reviews duplicating a train review | 0 |
| Near-duplicates (Jaccard ≥ 0.8 of word 5-gram shingles, MinHash 24 hashes / 8 bands + exact Jaccard check) between train and val/test | 0 found |
| Noise kept on purpose | HTML line breaks `<br />` (removed in preprocessing), typos, slang, spoilers: they are part of real input |

## Splits

| Split | Built from | n | positive | negative | positive share | mean words | median words |
|---|---|---|---|---|---|---|---|
| train | official train, 90%, stratified, seed 42 | 22,412 | 11,223 | 11,189 | 50.1% | 243.1 | 181 |
| validation | official train, 10%, stratified, seed 42 | 2,490 | 1,247 | 1,243 | 50.1% | 238.1 | 174 |
| test (held-out) | official test minus duplicates | 24,676 | 12,412 | 12,264 | 50.3% | 237.0 | 179 |

**Why this split.** The official test set is used untouched (apart from duplicate removal) as
the held-out test set, so results stay comparable with published IMDB numbers and keep the
movie-disjointness guarantee. Hyperparameters need a separate validation set; it is carved
from the training data only, stratified so both classes stay at ~50%. 10% (≈2.5k reviews)
gives a validation accuracy standard error of about ±0.6 points, enough to compare
hyperparameter settings.

**Known caveat.** Train and validation were split by review, not by movie, so a movie can
appear in both (the raw HF copy carries no movie IDs). Validation scores may therefore be
slightly optimistic; the test set does not have this problem because its movies are disjoint
from training.

Class balance is ~50/50 in every split, so accuracy is a meaningful headline metric; macro and
per-class precision / recall / F1 are reported as well.

Statistics file: `results/dataset_stats.json`. Plots: `results/plots/class_distribution.svg`,
`results/plots/length_distribution.svg`.
