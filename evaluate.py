"""Step 3 - final evaluation on the held-out TEST split (run once, after train.py).

    python3 evaluate.py

Nothing here is tuned: the models and hyperparameters were fixed by train.py using
validation data only. Threshold = 0.5 (fixed in config.json, not tuned).

Outputs
  results/test_metrics.json     all metrics for majority / Naive Bayes / logistic regression
  results/results_table.md      baseline vs proposed table (same test split)
  results/error_analysis.md     failure cases, class-wise and slice-wise performance
  results/plots/confusion_*.svg, roc_curve.svg, pr_curve.svg, top_features.svg
"""

import json
import math
import os
import time

from sentiment.data import CKPT, PLOTS, RESULTS, load_config, load_split, save_json
from sentiment.metrics import bootstrap_ci, pr_curve, roc_curve, summarize
from sentiment.models import LogisticRegression, MajorityClass, sigmoid
from sentiment.plots import bar_chart, confusion_svg, line_chart
from sentiment.preprocessing import NEGATIONS, clean, tokenize
from sentiment.vectorizer import TfidfVectorizer


def load(name):
    with open(os.path.join(CKPT, name), encoding="utf-8") as f:
        return json.load(f)


def mcnemar(y, a, b):
    """McNemar test (with continuity correction) for two classifiers on the same examples."""
    n01 = sum(1 for t, p, q in zip(y, a, b) if p == t and q != t)   # a right, b wrong
    n10 = sum(1 for t, p, q in zip(y, a, b) if p != t and q == t)   # a wrong, b right
    if n01 + n10 == 0:
        return {"a_right_b_wrong": 0, "a_wrong_b_right": 0, "chi2": 0.0, "p_value": 1.0}
    chi2 = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    return {"a_right_b_wrong": n01, "a_wrong_b_right": n10, "chi2": round(chi2, 2),
            "p_value": math.erfc(math.sqrt(chi2 / 2))}


def row(name, rep, n):
    return (f"| {name} | {rep['accuracy']:.4f} | {rep['macro']['precision']:.4f} | "
            f"{rep['macro']['recall']:.4f} | {rep['macro']['f1']:.4f} | {rep['roc_auc']:.4f} | {n} |")


def snippet(text, n=260):
    t = " ".join(clean(text).split())
    return (t[:n] + "...") if len(t) > n else t


def main():
    cfg = load_config()
    thr = cfg["evaluation"]["threshold"]
    te_text, yte, te_ids = load_split("test")
    tr_text, ytr, _ = load_split("train")
    vec = TfidfVectorizer.from_dict(load("vectorizer.json"))
    nbd = load("naive_bayes.json")
    lr = LogisticRegression.from_dict(load("logreg_best.json"))
    inv = vec.inverse_vocab()
    print(f"test={len(yte)}  vocabulary={vec.size}")

    t0 = time.time()
    feats = [vec.analyze(t) for t in te_text]
    Xte = [vec.tfidf(f) for f in feats]
    Cte = [vec.counts(f) for f in feats]
    feat_secs = time.time() - t0

    # ---------------------------------------------------------------- predictions
    maj = MajorityClass().fit(ytr)
    p_maj = maj.predict_proba(Xte)
    nb_w, nb_b = nbd["weights"], nbd["bias"]
    p_nb = [sigmoid(nb_b + sum(c * nb_w[j] for j, c in x.items())) for x in Cte]
    t0 = time.time()
    p_lr = lr.predict_proba(Xte)
    lr_secs = time.time() - t0

    reports = {}
    for name, probs in (("majority", p_maj), ("naive_bayes", p_nb), ("logreg", p_lr)):
        rep, pred = summarize(yte, probs, thr)
        rep["ci95"] = bootstrap_ci(yte, pred, cfg["evaluation"]["bootstrap_resamples"], seed=cfg["seed"])
        reports[name] = (rep, pred)
        print(f"{name:12} acc={rep['accuracy']:.4f}  macro-F1={rep['macro']['f1']:.4f}  "
              f"ROC-AUC={rep['roc_auc']:.4f}")
    rep_lr, pred_lr = reports["logreg"]
    rep_nb, pred_nb = reports["naive_bayes"]

    # ---------------------------------------------------------------- seed variability (test)
    seed_acc = []
    for s in cfg["logistic_regression"]["seeds_for_variability"]:
        m = LogisticRegression.from_dict(load(f"logreg_seed{s}.json"))
        r, _ = summarize(yte, m.predict_proba(Xte), thr)
        seed_acc.append({"seed": s, "accuracy": r["accuracy"], "macro_f1": r["macro"]["f1"]})
    accs = [s["accuracy"] for s in seed_acc]
    mu = sum(accs) / len(accs)
    sd = (sum((a - mu) ** 2 for a in accs) / (len(accs) - 1)) ** 0.5

    # ---------------------------------------------------------------- latency (end-to-end)
    sample = te_text[:500]
    t0 = time.perf_counter()
    for t in sample:
        lr.predict_proba([vec.tfidf(vec.analyze(t))])
    lat_ms = (time.perf_counter() - t0) / len(sample) * 1000

    sig = mcnemar(yte, pred_lr, pred_nb)

    # ---------------------------------------------------------------- slices for error analysis
    def acc_on(idx, pred):
        return sum(pred[i] == yte[i] for i in idx) / len(idx) if idx else float("nan")

    lengths = [len(f) for f in feats]
    slices = {}
    for name, lo, hi in (("short (<100 tokens)", 0, 100), ("medium (100-299)", 100, 300),
                         ("long (>=300)", 300, 10 ** 9)):
        idx = [i for i, L in enumerate(lengths) if lo <= L < hi]
        slices[name] = {"n": len(idx), "logreg": acc_on(idx, pred_lr), "naive_bayes": acc_on(idx, pred_nb)}
    has_neg = [any(t in NEGATIONS or t.endswith("n't") for t in tokenize(clean(x))) for x in te_text]
    for name, flag in (("contains negation", True), ("no negation", False)):
        idx = [i for i, h in enumerate(has_neg) if h == flag]
        slices[name] = {"n": len(idx), "logreg": acc_on(idx, pred_lr), "naive_bayes": acc_on(idx, pred_nb)}
    conf = [abs(p - 0.5) for p in p_lr]
    for name, lo, hi in (("low confidence (p in 0.4-0.6)", 0, 0.1), ("high confidence (p<0.1 or >0.9)", 0.4, 1)):
        idx = [i for i, c in enumerate(conf) if lo <= c < hi or (hi == 1 and c >= lo)]
        slices[name] = {"n": len(idx), "logreg": acc_on(idx, pred_lr), "naive_bayes": acc_on(idx, pred_nb)}

    w = lr.w

    def top_contrib(i, k=6):
        c = sorted(((w[j] * v, inv[j]) for j, v in Xte[i].items()), key=lambda t: -abs(t[0]))[:k]
        return ", ".join(f"`{f}` {s:+.2f}" for s, f in c)

    def examples(cond, key, k):
        idx = [i for i in range(len(yte)) if cond(i)]
        idx.sort(key=key)
        return idx[:k]

    fp = examples(lambda i: yte[i] == 0 and pred_lr[i] == 1, lambda i: -p_lr[i], 4)
    fn = examples(lambda i: yte[i] == 1 and pred_lr[i] == 0, lambda i: p_lr[i], 4)
    tp = examples(lambda i: yte[i] == 1 and pred_lr[i] == 1, lambda i: -p_lr[i], 2)
    tn = examples(lambda i: yte[i] == 0 and pred_lr[i] == 0, lambda i: p_lr[i], 2)
    borderline = examples(lambda i: pred_lr[i] != yte[i], lambda i: abs(p_lr[i] - 0.5), 2)

    order = sorted(range(len(w)), key=lambda j: w[j])
    top_pos = [(inv[j], w[j]) for j in order[::-1][:15]]
    top_neg = [(inv[j], w[j]) for j in order[:15]]

    # ---------------------------------------------------------------- plots
    confusion_svg(os.path.join(PLOTS, "confusion_logreg.svg"), "Confusion matrix - logistic regression (test)", rep_lr["confusion"])
    confusion_svg(os.path.join(PLOTS, "confusion_naive_bayes.svg"), "Confusion matrix - Naive Bayes (test)", rep_nb["confusion"])
    thin = lambda pts: pts[:: max(1, len(pts) // 400)] + [pts[-1]]
    line_chart(os.path.join(PLOTS, "roc_curve.svg"), "ROC curve (test)",
               [(f"LogReg AUC={rep_lr['roc_auc']:.3f}", thin(roc_curve(yte, p_lr))),
                (f"NB AUC={rep_nb['roc_auc']:.3f}", thin(roc_curve(yte, p_nb)))],
               "false positive rate", "true positive rate", y_range=(0, 1))
    line_chart(os.path.join(PLOTS, "pr_curve.svg"), "Precision-recall curve (test, positive class)",
               [(f"LogReg AP={rep_lr['pr_auc']:.3f}", thin(pr_curve(yte, p_lr))),
                (f"NB AP={rep_nb['pr_auc']:.3f}", thin(pr_curve(yte, p_nb)))],
               "recall", "precision", y_range=(0.5, 1))
    bar_chart(os.path.join(PLOTS, "top_features.svg"), "Largest logistic-regression weights (|w|)",
              [(f"+ {f}", round(v, 2)) for f, v in top_pos[:8]] + [(f"− {f}", round(-v, 2)) for f, v in top_neg[:8]],
              "absolute weight")

    # ---------------------------------------------------------------- write results
    summary = {
        "split": "test", "n": len(yte), "threshold": thr,
        "class_distribution": {"positive": sum(yte), "negative": len(yte) - sum(yte)},
        "models": {k: v[0] for k, v in reports.items()},
        "mcnemar_logreg_vs_nb": sig,
        "seed_variability_test": {"runs": seed_acc, "accuracy_mean": mu, "accuracy_std": sd},
        "efficiency": {"feature_extraction_seconds_test": round(feat_secs, 1),
                       "logreg_scoring_seconds_test": round(lr_secs, 2),
                       "throughput_reviews_per_second": round(len(yte) / (feat_secs + lr_secs)),
                       "latency_ms_per_review_end_to_end": round(lat_ms, 3)},
        "slices": slices,
        "top_positive_features": top_pos, "top_negative_features": top_neg,
    }
    save_json(summary, RESULTS, "test_metrics.json")

    n = len(yte)
    table = ["| Model / Experiment | Acc | Prec (macro) | Rec (macro) | F1 (macro) | ROC-AUC | Test n |",
             "|---|---|---|---|---|---|---|",
             row("Baseline 0: majority class", reports["majority"][0], n),
             row("Baseline 1: Multinomial Naive Bayes", rep_nb, n),
             row("Proposed: TF-IDF + logistic regression (SGD)", rep_lr, n)]
    ci = rep_lr["ci95"]
    lines = ["# Results on the held-out test split", "",
             f"Split: official IMDB test set after duplicate removal, n = {n} "
             f"({sum(yte)} positive / {n - sum(yte)} negative). Threshold 0.5. "
             "All three models use the same split and the same vocabulary.", ""] + table + [
        "",
        f"95% bootstrap CI (1000 resamples), logistic regression: accuracy "
        f"[{ci['accuracy'][0]:.4f}, {ci['accuracy'][1]:.4f}], macro-F1 [{ci['macro_f1'][0]:.4f}, {ci['macro_f1'][1]:.4f}].",
        f"Naive Bayes: accuracy [{rep_nb['ci95']['accuracy'][0]:.4f}, {rep_nb['ci95']['accuracy'][1]:.4f}].",
        "",
        f"McNemar test, LogReg vs NB on the same {n} reviews: LogReg right & NB wrong = {sig['a_right_b_wrong']}, "
        f"LogReg wrong & NB right = {sig['a_wrong_b_right']}, chi² = {sig['chi2']}, p = {sig['p_value']:.2g}.",
        "",
        f"Seed variability (seeds {[s['seed'] for s in seed_acc]}, same hyperparameters): "
        f"test accuracy {mu:.4f} ± {sd:.4f} (sample std).",
        "",
        "## Class-wise results (logistic regression, test)", "",
        "| Class | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
    for c in ("negative", "positive"):
        pc = rep_lr["per_class"][c]
        lines.append(f"| {c} | {pc['precision']:.4f} | {pc['recall']:.4f} | {pc['f1']:.4f} | {pc['support']} |")
    lines += ["", f"Macro-F1 {rep_lr['macro']['f1']:.4f} · weighted-F1 {rep_lr['weighted']['f1']:.4f} · "
              f"micro-F1 = accuracy {rep_lr['accuracy']:.4f} · PR-AUC (AP) {rep_lr['pr_auc']:.4f}"]
    with open(os.path.join(RESULTS, "results_table.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    (tn_, fp_), (fn_, tp_) = rep_lr["confusion"]
    ea = ["# Error analysis (logistic regression, test split)", "",
          f"Confusion matrix: TN = {tn_}, FP = {fp_}, FN = {fn_}, TP = {tp_}. "
          f"False positives (negative reviews called positive): {fp_}; false negatives: {fn_}.", "",
          "## Accuracy by slice", "", "| Slice | n | LogReg acc | NB acc |", "|---|---|---|---|"]
    for k, v in slices.items():
        ea.append(f"| {k} | {v['n']} | {v['logreg']:.4f} | {v['naive_bayes']:.4f} |")
    ea += ["", "## Most influential features (global)", "",
           "Positive: " + ", ".join(f"`{f}`" for f, _ in top_pos),
           "", "Negative: " + ", ".join(f"`{f}`" for f, _ in top_neg), ""]

    def block(title, idx):
        out = [f"## {title}", ""]
        for i in idx:
            out += [f"**{te_ids[i]}** · true = {'positive' if yte[i] else 'negative'} · "
                    f"P(positive) = {p_lr[i]:.3f}", "",
                    f"> {snippet(te_text[i])}", "",
                    f"Top contributions (w·x): {top_contrib(i)}", ""]
        return out

    ea += block("Confident false positives (negative reviews predicted positive)", fp)
    ea += block("Confident false negatives (positive reviews predicted negative)", fn)
    ea += block("Borderline errors (P close to 0.5)", borderline)
    ea += block("Correct examples - positive", tp)
    ea += block("Correct examples - negative", tn)
    with open(os.path.join(RESULTS, "error_analysis.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(ea) + "\n")
    print(f"latency {lat_ms:.2f} ms/review · McNemar p={sig['p_value']:.2g} · seeds acc {mu:.4f}±{sd:.4f}")
    print("Wrote results/test_metrics.json, results/results_table.md, results/error_analysis.md")


if __name__ == "__main__":
    main()
