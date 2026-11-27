"""Inference: load the selected checkpoint and explain a prediction step by step."""

import json
import os

from .data import CKPT
from .models import LogisticRegression, sigmoid
from .preprocessing import pipeline_steps
from .vectorizer import ngrams


class SentimentModel:
    def __init__(self, ckpt_dir=CKPT):
        from .vectorizer import TfidfVectorizer
        need = ["vectorizer.json", "logreg_best.json", "naive_bayes.json"]
        missing = [n for n in need if not os.path.exists(os.path.join(ckpt_dir, n))]
        if missing:
            raise SystemExit(f"Missing checkpoints {missing} - run prepare_data.py and train.py first.")
        load = lambda n: json.load(open(os.path.join(ckpt_dir, n), encoding="utf-8"))
        self.vec = TfidfVectorizer.from_dict(load("vectorizer.json"))
        self.lr = LogisticRegression.from_dict(load("logreg_best.json"))
        self.w = self.lr.w
        nb = load("naive_bayes.json")
        self.nb_w, self.nb_b = nb["weights"], nb["bias"]
        self.inv = self.vec.inverse_vocab()

    def predict(self, text):
        x = self.vec.tfidf(self.vec.analyze(text))
        p = self.lr.predict_proba([x])[0]
        return ("positive" if p >= 0.5 else "negative"), p

    def explain(self, text):
        steps = pipeline_steps(text)
        feats = ngrams(steps["stems"], self.vec.ngram_max)
        ids = self.vec.token_ids(feats)
        x = self.vec.tfidf(feats)
        contrib = sorted(((self.inv[j], v, self.w[j], self.w[j] * v) for j, v in x.items()),
                         key=lambda t: -abs(t[3]))
        z = self.lr.b + sum(c for *_, c in contrib)
        p = sigmoid(z)
        counts = self.vec.counts(feats)
        p_nb = sigmoid(self.nb_b + sum(c * self.nb_w[j] for j, c in counts.items()))
        return {"steps": steps, "features": feats, "token_ids": ids,
                "oov": [f for f in feats if f not in self.vec.vocab],
                "contributions": contrib, "bias": self.lr.b, "logit": z, "probability": p,
                "label": "positive" if p >= 0.5 else "negative", "nb_probability": p_nb}


def format_explanation(r, k=12):
    s = r["steps"]
    L = ["1. Cleaned text:      " + s["cleaned"][:300],
         "2. Tokens:            " + " ".join(s["tokens"][:40]),
         "3. Negation marking:  " + " ".join(s["negation"][:40]),
         "4. Stop-words removed:" + " " + " ".join(s["no_stopwords"][:40]),
         "5. Porter stems:      " + " ".join(s["stems"][:40]),
         f"6. Uni+bigram features: {len(r['features'])}  ->  in vocabulary: {len(r['token_ids'])}, "
         f"out-of-vocabulary (ignored): {len(r['oov'])}",
         "   Token IDs:         " + " ".join(map(str, r["token_ids"][:20])) + (" ..." if len(r["token_ids"]) > 20 else ""),
         "",
         f"7. Forward pass  z = b + Σ w_j·x_j   (top {k} terms by |w·x|)",
         f"   {'feature':28} {'tf-idf x':>9} {'weight w':>9} {'w·x':>8}"]
    for f, x, w, c in r["contributions"][:k]:
        L.append(f"   {f[:28]:28} {x:9.3f} {w:+9.3f} {c:+8.3f}")
    rest = sum(c for *_, c in r["contributions"][k:])
    L += [f"   {'(all other features)':28} {'':9} {'':9} {rest:+8.3f}",
          f"   {'bias b':28} {'':9} {'':9} {r['bias']:+8.3f}",
          f"   logit z = {r['logit']:+.3f}",
          f"8. P(positive) = sigmoid(z) = 1 / (1 + e^(-z)) = {r['probability']:.3f}"
          f"  ->  {r['label'].upper()} (threshold 0.5)",
          f"   Naive Bayes baseline for comparison: P(positive) = {r['nb_probability']:.3f}"]
    return "\n".join(L)
