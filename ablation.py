"""Optional - preprocessing ablation on the VALIDATION split (run after train.py).

    python3 ablation.py

Each variant switches off one preprocessing step, re-fits the vectorizer on train,
and trains logistic regression with the hyperparameters selected by train.py.
Only validation data is used, so this does not touch the test set.

Output: results/ablation.json, results/ablation.md
"""

import json
import os

from sentiment.data import RESULTS, load_config, load_split, save_json
from sentiment.vectorizer import TfidfVectorizer
from train import train_logreg

VARIANTS = [
    ("full pipeline (selected)", {}),
    ("unigrams only (no bigrams)", {"ngram_max": 1}),
    ("no negation marking", {"use_negation": False}),
    ("no stemming", {"use_stemming": False}),
    ("keep stop-words", {"use_stopwords": False}),
]


def main():
    cfg = load_config()
    lcfg = cfg["logistic_regression"]
    with open(os.path.join(RESULTS, "train_summary.json")) as f:
        sel = json.load(f)["selected"]
    tr_text, ytr, _ = load_split("train")
    va_text, yva, _ = load_split("val")
    rows = []
    for name, override in VARIANTS:
        vec = TfidfVectorizer(**{**cfg["vectorizer"], **override})
        feats = [vec.analyze(t) for t in tr_text]
        vec.fit(analyzed=feats)
        Xtr = [vec.tfidf(f) for f in feats]
        Xva = vec.transform(va_text)
        _, hist, ep, secs = train_logreg(Xtr, ytr, Xva, yva, vec.size, sel["lr"], sel["l2"],
                                         cfg["seed"], lcfg, name)
        h = hist[ep - 1]
        rows.append({"variant": name, "vocabulary": vec.size, "best_epoch": ep,
                     "val_loss": round(h["val_loss"], 4), "val_accuracy": round(h["val_accuracy"], 4),
                     "val_macro_f1": round(h["val_macro_f1"], 4)})
        print(rows[-1])
    save_json(rows, RESULTS, "ablation.json")
    base = rows[0]["val_accuracy"]
    md = ["# Preprocessing ablation (validation split)", "",
          f"Logistic regression, lr = {sel['lr']}, L2 = {sel['l2']}, seed {cfg['seed']}; "
          f"validation n = {len(yva)}. One step switched off at a time.", "",
          "| Variant | Vocabulary | Val loss | Val acc | Δ acc vs full | Val macro-F1 |",
          "|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['variant']} | {r['vocabulary']} | {r['val_loss']} | {r['val_accuracy']:.4f} | "
                  f"{r['val_accuracy'] - base:+.4f} | {r['val_macro_f1']:.4f} |")
    md += ["", "Validation n = %d, so one review = 0.04 percentage points; differences below "
           "~1 point are within noise (see seed variability in train_summary.json)." % len(yva)]
    with open(os.path.join(RESULTS, "ablation.md"), "w") as f:
        f.write("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
