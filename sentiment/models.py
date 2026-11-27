"""Models, all implemented from scratch.

MajorityClass        trivial baseline: always predicts the most frequent training label
MultinomialNB        classical baseline: Naive Bayes on n-gram counts, closed-form "training"
LogisticRegression   proposed model: linear classifier on TF-IDF vectors, trained with
                     mini-batch SGD on binary cross-entropy + L2 regularization

Logistic regression, forward pass for one document x (sparse TF-IDF vector):
    z = b + sum_j w_j * x_j          (logit)
    p = sigmoid(z) = 1 / (1 + e^-z)  (probability of the positive class)
Loss (binary cross-entropy, averaged over the batch) + L2 penalty:
    L = -[y log p + (1 - y) log(1 - p)] + (lambda / 2) * ||w||^2
Gradient:   dL/dw_j = (p - y) * x_j + lambda * w_j,     dL/db = (p - y)
Update:     w <- w - lr * grad_w,   b <- b - lr * bias_lr_scale * grad_b
"""

import math
import random


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def bce(p, y, eps=1e-12):
    p = min(max(p, eps), 1 - eps)
    return -(y * math.log(p) + (1 - y) * math.log(1 - p))


# ======================================================================= baselines

class MajorityClass:
    name = "Majority class"

    def fit(self, y):
        self.label = 1 if sum(y) * 2 >= len(y) else 0
        self.p = sum(y) / len(y)
        return self

    def predict_proba(self, X):
        return [self.p] * len(X)


class MultinomialNB:
    """log P(c|x) ∝ log P(c) + sum_j x_j log P(j|c),
    P(j|c) = (count(j,c) + alpha) / (sum_k count(k,c) + alpha * V)   (Laplace smoothing)."""
    name = "Multinomial Naive Bayes"

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X_counts, y, vocab_size):
        counts = {0: [0.0] * vocab_size, 1: [0.0] * vocab_size}
        docs = {0: 0, 1: 0}
        for x, label in zip(X_counts, y):
            docs[label] += 1
            row = counts[label]
            for j, c in x.items():
                row[j] += c
        self.log_prior = {c: math.log(docs[c] / len(y)) for c in (0, 1)}
        self.log_lik = {}
        for c in (0, 1):
            total = sum(counts[c]) + self.alpha * vocab_size
            self.log_lik[c] = [math.log((n + self.alpha) / total) for n in counts[c]]
        # weight of token j toward the positive class (log-likelihood ratio)
        self.weights = [a - b for a, b in zip(self.log_lik[1], self.log_lik[0])]
        self.bias = self.log_prior[1] - self.log_prior[0]
        return self

    def logit(self, x):
        return self.bias + sum(c * self.weights[j] for j, c in x.items())

    def predict_proba(self, X):
        return [sigmoid(self.logit(x)) for x in X]

    @property
    def n_params(self):
        return 2 * len(self.weights) + 2


# ======================================================================= proposed model

class LogisticRegression:
    name = "TF-IDF + Logistic Regression"

    def __init__(self, n_features, lr=1.0, lr_decay=0.1, l2=1e-5, batch_size=64, seed=0,
                 bias_lr_scale=0.01):
        self.n = n_features
        self.lr0, self.lr_decay, self.l2 = lr, lr_decay, l2
        # The bias always sees input 1.0, while unit-normalised TF-IDF features are ~0.09,
        # so the loss is ~100x more curved along b. A shared step makes b oscillate
        # (observed: b jumping between -3.7 and +4.4 across epochs at lr=32), so the
        # bias uses a scaled step lr * bias_lr_scale (diagonal preconditioning).
        self.bias_lr_scale = bias_lr_scale
        self.batch_size = batch_size
        self.seed = seed
        # Zero initialisation: the loss is convex, so init does not change the optimum;
        # the seed only controls the shuffling order of mini-batches.
        self._v = [0.0] * n_features   # w = scale * v  (lazy L2 decay, see _decay)
        self._scale = 1.0
        self.b = 0.0
        self.rng = random.Random(seed)

    # ------------------------------------------------------------ weights
    @property
    def w(self):
        s = self._scale
        return [s * v for v in self._v]

    def _decay(self, factor):
        """Apply w <- factor * w to ALL weights in O(1) by rescaling instead of looping."""
        self._scale *= factor
        if self._scale < 1e-6:
            self._v = [self._scale * v for v in self._v]
            self._scale = 1.0

    # ------------------------------------------------------------ forward
    def logit(self, x):
        v = self._v
        return self.b + self._scale * sum(v[j] * val for j, val in x.items())

    def predict_proba(self, X):
        return [sigmoid(self.logit(x)) for x in X]

    def loss(self, X, y):
        """Mean BCE (data term only, comparable between train and validation)."""
        return sum(bce(p, t) for p, t in zip(self.predict_proba(X), y)) / len(y)

    # ------------------------------------------------------------ training
    def lr_at(self, epoch):
        """Inverse-time decay schedule: lr_t = lr0 / (1 + decay * epoch)."""
        return self.lr0 / (1 + self.lr_decay * epoch)

    def train_epoch(self, X, y, epoch):
        lr = self.lr_at(epoch)
        idx = list(range(len(X)))
        self.rng.shuffle(idx)
        running, bs = 0.0, self.batch_size
        for start in range(0, len(idx), bs):
            batch = idx[start:start + bs]
            grad, gb = {}, 0.0
            for i in batch:                                   # forward + backward
                x, t = X[i], y[i]
                p = sigmoid(self.logit(x))
                running += bce(p, t)
                err = p - t                                   # dL/dz
                gb += err
                for j, val in x.items():
                    grad[j] = grad.get(j, 0.0) + err * val
            m = len(batch)
            self._decay(1 - lr * self.l2)                     # L2 part of the update
            inv = lr / (m * self._scale)
            v = self._v
            for j, g in grad.items():                         # data part of the update
                v[j] -= inv * g
            self.b -= lr * self.bias_lr_scale * gb / m
        return running / len(X), lr

    # ------------------------------------------------------------ persistence
    @property
    def n_params(self):
        return self.n + 1

    def to_dict(self):
        return {"w": [round(x, 7) for x in self.w], "b": self.b,
                "hyper": {"lr": self.lr0, "lr_decay": self.lr_decay, "l2": self.l2,
                          "batch_size": self.batch_size, "seed": self.seed,
                          "bias_lr_scale": self.bias_lr_scale}}

    @classmethod
    def from_dict(cls, d):
        h = d["hyper"]
        m = cls(len(d["w"]), h["lr"], h["lr_decay"], h["l2"], h["batch_size"], h["seed"],
                h.get("bias_lr_scale", 1.0))
        m._v = list(d["w"])
        m.b = d["b"]
        return m
