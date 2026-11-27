"""Evaluation metrics, implemented from their definitions.

Labels: 1 = positive, 0 = negative. Decision threshold 0.5 on P(positive).
"""

import random


def confusion(y_true, y_pred):
    """[[TN, FP], [FN, TP]] - rows = true class (neg, pos), columns = predicted."""
    tn = fp = fn = tp = 0
    for t, p in zip(y_true, y_pred):
        if t == 1:
            tp += p == 1
            fn += p == 0
        else:
            fp += p == 1
            tn += p == 0
    return [[tn, fp], [fn, tp]]


def _prf(tp, fp, fn):
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1


def classification_report(y_true, y_pred):
    (tn, fp), (fn, tp) = confusion(y_true, y_pred)
    n = len(y_true)
    pos = _prf(tp, fp, fn)                  # positive class
    neg = _prf(tn, fn, fp)                  # negative class: roles swap
    support = {"negative": tn + fp, "positive": fn + tp}
    per_class = {
        "negative": dict(zip(("precision", "recall", "f1"), neg), support=support["negative"]),
        "positive": dict(zip(("precision", "recall", "f1"), pos), support=support["positive"]),
    }
    macro = {k: (per_class["negative"][k] + per_class["positive"][k]) / 2
             for k in ("precision", "recall", "f1")}
    weighted = {k: (per_class["negative"][k] * support["negative"]
                    + per_class["positive"][k] * support["positive"]) / n
                for k in ("precision", "recall", "f1")}
    # micro-averaged P = R = F1 = accuracy for single-label classification
    return {"n": n, "accuracy": (tp + tn) / n, "confusion": [[tn, fp], [fn, tp]],
            "per_class": per_class, "macro": macro, "weighted": weighted}


def roc_curve(y_true, scores):
    """Points (FPR, TPR) obtained by sweeping the threshold over every score."""
    pairs = sorted(zip(scores, y_true), key=lambda p: -p[0])
    P = sum(y_true)
    N = len(y_true) - P
    tp = fp = 0
    pts = [(0.0, 0.0)]
    for i, (s, t) in enumerate(pairs):
        tp += t
        fp += 1 - t
        if i + 1 == len(pairs) or pairs[i + 1][0] != s:
            pts.append((fp / N, tp / P))
    return pts


def roc_auc(y_true, scores):
    """Area under ROC = probability that a random positive outranks a random negative."""
    pts = roc_curve(y_true, scores)
    return sum((x2 - x1) * (y1 + y2) / 2 for (x1, y1), (x2, y2) in zip(pts, pts[1:]))


def pr_curve(y_true, scores):
    pairs = sorted(zip(scores, y_true), key=lambda p: -p[0])
    P = sum(y_true)
    tp = fp = 0
    pts = []
    for i, (s, t) in enumerate(pairs):
        tp += t
        fp += 1 - t
        if i + 1 == len(pairs) or pairs[i + 1][0] != s:
            pts.append((tp / P, tp / (tp + fp)))
    return pts


def average_precision(y_true, scores):
    """PR-AUC as average precision: sum over thresholds of (R_k - R_{k-1}) * P_k."""
    ap, prev_r = 0.0, 0.0
    for r, p in pr_curve(y_true, scores):
        ap += (r - prev_r) * p
        prev_r = r
    return ap


def bootstrap_ci(y_true, y_pred, n_boot=1000, seed=0, alpha=0.05):
    """95% percentile bootstrap confidence intervals for accuracy and macro-F1."""
    rng = random.Random(seed)
    n = len(y_true)
    accs, f1s = [], []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        yt = [y_true[i] for i in idx]
        yp = [y_pred[i] for i in idx]
        (tn, fp), (fn, tp) = confusion(yt, yp)
        accs.append((tp + tn) / n)
        f1s.append((_prf(tp, fp, fn)[2] + _prf(tn, fn, fp)[2]) / 2)
    lo, hi = int(n_boot * alpha / 2), int(n_boot * (1 - alpha / 2)) - 1
    accs.sort()
    f1s.sort()
    return {"accuracy": [accs[lo], accs[hi]], "macro_f1": [f1s[lo], f1s[hi]],
            "n_boot": n_boot, "level": 1 - alpha}


def summarize(y_true, probs, threshold=0.5):
    y_pred = [1 if p >= threshold else 0 for p in probs]
    rep = classification_report(y_true, y_pred)
    if len(set(probs)) > 1:
        rep["roc_auc"] = roc_auc(y_true, probs)
        rep["pr_auc"] = average_precision(y_true, probs)
    else:                                   # constant scores (majority baseline)
        rep["roc_auc"] = 0.5
        rep["pr_auc"] = sum(y_true) / len(y_true)
    rep["threshold"] = threshold
    return rep, y_pred
