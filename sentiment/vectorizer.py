"""Bag-of-n-grams vectorizer with TF-IDF weighting, fit on the training split only.

A document becomes a sparse vector: a dict {token_id: value}.
  - vocabulary : n-grams kept by document frequency (min_df, max_features)
  - token IDs  : position of the n-gram in the vocabulary (0 .. V-1)
  - tf         : 1 + log(count)            (sublinear term frequency)
  - idf        : log((1 + N) / (1 + df)) + 1  (smoothed inverse document frequency)
  - norm       : each vector is scaled to unit L2 length

Because the representation is a bag of n-grams there is no sequence length,
padding, truncation or attention mask: every review, short or long, maps to one
fixed-dimensional (V) sparse vector. Out-of-vocabulary n-grams are dropped.
"""

import math
from collections import Counter

from .preprocessing import preprocess


def ngrams(tokens, n_max):
    feats = list(tokens)
    for n in range(2, n_max + 1):
        feats += [" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    return feats


class TfidfVectorizer:
    def __init__(self, ngram_max=2, min_df=3, max_features=50_000, sublinear_tf=True,
                 use_negation=True, use_stopwords=True, use_stemming=True):
        self.ngram_max = ngram_max
        self.min_df = min_df
        self.max_features = max_features
        self.sublinear_tf = sublinear_tf
        self.prep = dict(use_negation=use_negation, use_stopwords=use_stopwords,
                         use_stemming=use_stemming)
        self.vocab = {}          # n-gram -> token id
        self.idf = []            # token id -> idf weight

    # ------------------------------------------------------------ analysis
    def analyze(self, text):
        return ngrams(preprocess(text, **self.prep), self.ngram_max)

    # ------------------------------------------------------------ fit
    def fit(self, texts=None, analyzed=None):
        """Build vocabulary and idf from TRAINING documents only."""
        docs = analyzed if analyzed is not None else [self.analyze(t) for t in texts]
        df = Counter()
        for feats in docs:
            df.update(set(feats))
        kept = [(f, c) for f, c in df.items() if c >= self.min_df]
        kept.sort(key=lambda fc: (-fc[1], fc[0]))          # deterministic order
        kept = kept[: self.max_features]
        self.vocab = {f: i for i, (f, _) in enumerate(kept)}
        n = len(docs)
        self.idf = [math.log((1 + n) / (1 + c)) + 1 for _, c in kept]
        return self

    # ------------------------------------------------------------ transform
    def token_ids(self, feats):
        return [self.vocab[f] for f in feats if f in self.vocab]

    def counts(self, feats):
        """Raw count vector (used by Naive Bayes)."""
        return dict(Counter(self.token_ids(feats)))

    def tfidf(self, feats):
        cnt = Counter(self.token_ids(feats))
        vec = {}
        for j, c in cnt.items():
            tf = 1 + math.log(c) if self.sublinear_tf else c
            vec[j] = tf * self.idf[j]
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {j: v / norm for j, v in vec.items()}

    def transform(self, texts):
        return [self.tfidf(self.analyze(t)) for t in texts]

    # ------------------------------------------------------------ persistence
    @property
    def size(self):
        return len(self.vocab)

    def inverse_vocab(self):
        inv = [None] * len(self.vocab)
        for f, i in self.vocab.items():
            inv[i] = f
        return inv

    def to_dict(self):
        return {"ngram_max": self.ngram_max, "min_df": self.min_df,
                "max_features": self.max_features, "sublinear_tf": self.sublinear_tf,
                "prep": self.prep, "vocab": self.inverse_vocab(), "idf": self.idf}

    @classmethod
    def from_dict(cls, d):
        v = cls(d["ngram_max"], d["min_df"], d["max_features"], d["sublinear_tf"], **d["prep"])
        v.vocab = {f: i for i, f in enumerate(d["vocab"])}
        v.idf = d["idf"]
        return v
