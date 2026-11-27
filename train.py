"""Step 2 - train baselines and the proposed model, select hyperparameters on VALIDATION.

    python3 train.py

The test split is never loaded here. Model selection uses only train + validation.

Outputs
  checkpoints/vectorizer.json          vocabulary + idf (fit on train only)
  checkpoints/naive_bayes.json         baseline
  checkpoints/logreg_best.json         selected model (reported model)
  checkpoints/logreg_seed{1,2,3}.json  same hyperparameters, other seeds (variability)
  results/experiments.jsonl            one line per training run (config, epochs, val metrics)
  results/train_summary.json           selection rule, chosen config, timings, sizes
  results/history_best.json            per-epoch losses/metrics of the selected run
  results/plots/learning_curves.svg, results/plots/val_metric_curves.svg
"""

import json
import os
import time
import tracemalloc
from datetime import datetime, timezone

from sentiment.data import CKPT, PLOTS, RESULTS, hardware, load_config, load_split, save_json
from sentiment.metrics import summarize
from sentiment.models import LogisticRegression, MajorityClass, MultinomialNB, bce
from sentiment.plots import line_chart
from sentiment.vectorizer import TfidfVectorizer


def log_run(record):
    with open(os.path.join(RESULTS, "experiments.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def short(rep):
    return {"accuracy": round(rep["accuracy"], 4), "macro_f1": round(rep["macro"]["f1"], 4),
            "roc_auc": round(rep["roc_auc"], 4)}


def train_logreg(Xtr, ytr, Xva, yva, n_features, lr, l2, seed, lcfg, tag):
    """Train with early stopping on validation loss; keep the best epoch's weights."""
    model = LogisticRegression(n_features, lr=lr, lr_decay=lcfg["lr_decay"], l2=l2,
                               batch_size=lcfg["batch_size"], seed=seed,
                               bias_lr_scale=lcfg["bias_lr_scale"])
    history, best, best_state, bad = [], float("inf"), None, 0
    t0 = time.time()
    for epoch in range(1, lcfg["max_epochs"] + 1):
        running, cur_lr = model.train_epoch(Xtr, ytr, epoch - 1)
        tr_loss = model.loss(Xtr, ytr)
        va_probs = model.predict_proba(Xva)
        va_rep, _ = summarize(yva, va_probs)
        va_loss = sum(bce(p, t) for p, t in zip(va_probs, yva)) / len(yva)
        history.append({"epoch": epoch, "lr": cur_lr, "train_loss": tr_loss,
                        "train_loss_running": running, "val_loss": va_loss,
                        "val_accuracy": va_rep["accuracy"], "val_macro_f1": va_rep["macro"]["f1"],
                        "seconds": round(time.time() - t0, 1)})
        print(f"  [{tag}] epoch {epoch:2}  lr={cur_lr:.3f}  train_loss={tr_loss:.4f}  "
              f"val_loss={va_loss:.4f}  val_acc={va_rep['accuracy']:.4f}")
        if va_loss < best - 1e-5:
            best, bad = va_loss, 0
            best_state = (list(model._v), model._scale, model.b, epoch)
        else:
            bad += 1
            if bad >= lcfg["early_stopping_patience"]:
                break
    v, scale, b, best_epoch = best_state
    model._v, model._scale, model.b = v, scale, b
    return model, history, best_epoch, time.time() - t0


def main():
    cfg = load_config()
    vcfg, lcfg = cfg["vectorizer"], cfg["logistic_regression"]
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(PLOTS, exist_ok=True)
    os.makedirs(CKPT, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tracemalloc.start()

    tr_text, ytr, _ = load_split("train")
    va_text, yva, _ = load_split("val")
    print(f"train={len(ytr)}  val={len(yva)}  (test split is not loaded during training)")

    # ---------------------------------------------------------------- features
    t0 = time.time()
    vec = TfidfVectorizer(**vcfg)
    tr_feats = [vec.analyze(t) for t in tr_text]
    vec.fit(analyzed=tr_feats)                       # vocabulary + idf from TRAIN only
    Xtr = [vec.tfidf(f) for f in tr_feats]
    Ctr = [vec.counts(f) for f in tr_feats]
    va_feats = [vec.analyze(t) for t in va_text]
    Xva = [vec.tfidf(f) for f in va_feats]
    Cva = [vec.counts(f) for f in va_feats]
    feat_time = time.time() - t0
    nnz = sum(len(x) for x in Xtr) / len(Xtr)
    oov = 1 - sum(len(vec.token_ids(f)) for f in va_feats) / max(1, sum(len(f) for f in va_feats))
    print(f"vocabulary={vec.size}  mean non-zeros/doc={nnz:.1f}  val OOV rate={oov:.1%}  "
          f"({feat_time:.1f}s)")
    save_json(vec.to_dict(), CKPT, "vectorizer.json")

    # ---------------------------------------------------------------- baselines
    maj = MajorityClass().fit(ytr)
    maj_rep, _ = summarize(yva, maj.predict_proba(Xva))
    t0 = time.time()
    nb = MultinomialNB(cfg["naive_bayes"]["alpha"]).fit(Ctr, ytr, vec.size)
    nb_time = time.time() - t0
    nb_rep, _ = summarize(yva, nb.predict_proba(Cva))
    save_json({"weights": [round(w, 6) for w in nb.weights], "bias": nb.bias,
               "alpha": nb.alpha}, CKPT, "naive_bayes.json")
    for name, rep, extra in (("majority", maj_rep, {}), ("naive_bayes", nb_rep, {"train_seconds": round(nb_time, 2)})):
        log_run({"run_id": run_id, "model": name, "split": "val", **short(rep), **extra})
        print(f"{name:12} val acc={rep['accuracy']:.4f}  macro-F1={rep['macro']['f1']:.4f}")

    # ---------------------------------------------------------------- grid search (val)
    grid = [(lr, l2) for lr in lcfg["grid"]["lr"] for l2 in lcfg["grid"]["l2"]]
    runs = []
    for lr, l2 in grid:
        tag = f"lr={lr} l2={l2:g}"
        model, hist, best_ep, secs = train_logreg(Xtr, ytr, Xva, yva, vec.size, lr, l2,
                                                  cfg["seed"], lcfg, tag)
        best_row = hist[best_ep - 1]
        rec = {"run_id": run_id, "model": "logreg", "split": "val", "lr": lr, "l2": l2,
               "seed": cfg["seed"], "batch_size": lcfg["batch_size"], "epochs_run": len(hist),
               "best_epoch": best_ep, "val_loss": round(best_row["val_loss"], 5),
               "val_accuracy": round(best_row["val_accuracy"], 4),
               "val_macro_f1": round(best_row["val_macro_f1"], 4),
               "train_loss": round(best_row["train_loss"], 5), "train_seconds": round(secs, 1)}
        log_run(rec)
        runs.append((rec, model, hist))

    # selection rule: lowest validation loss at the checkpointed epoch
    best_rec, best_model, best_hist = min(runs, key=lambda r: r[0]["val_loss"])
    print(f"\nSelected: lr={best_rec['lr']} l2={best_rec['l2']:g} epoch={best_rec['best_epoch']} "
          f"val_loss={best_rec['val_loss']} val_acc={best_rec['val_accuracy']}")
    save_json({**best_model.to_dict(), "best_epoch": best_rec["best_epoch"],
               "selected_by": "lowest validation loss", "run_id": run_id},
              CKPT, "logreg_best.json")
    save_json(best_hist, RESULTS, "history_best.json")

    # ---------------------------------------------------------------- seed variability
    seed_runs = []
    for s in lcfg["seeds_for_variability"]:
        m, h, ep, secs = train_logreg(Xtr, ytr, Xva, yva, vec.size, best_rec["lr"],
                                      best_rec["l2"], s, lcfg, f"seed {s}")
        row = h[ep - 1]
        rec = {"run_id": run_id, "model": "logreg_seed", "split": "val", "lr": best_rec["lr"],
               "l2": best_rec["l2"], "seed": s, "best_epoch": ep, "epochs_run": len(h),
               "val_loss": round(row["val_loss"], 5), "val_accuracy": round(row["val_accuracy"], 4),
               "val_macro_f1": round(row["val_macro_f1"], 4), "train_seconds": round(secs, 1)}
        log_run(rec)
        seed_runs.append(rec)
        save_json(m.to_dict(), CKPT, f"logreg_seed{s}.json")

    # ---------------------------------------------------------------- plots
    ep = [h["epoch"] for h in best_hist]
    title = f"Learning curves - selected run (lr={best_rec['lr']}, L2={best_rec['l2']:g})"
    line_chart(os.path.join(PLOTS, "learning_curves.svg"), title,
               [("train loss", list(zip(ep, [h["train_loss"] for h in best_hist]))),
                ("validation loss", list(zip(ep, [h["val_loss"] for h in best_hist])))],
               "epoch", "binary cross-entropy", marker_x=best_rec["best_epoch"],
               marker_label="selected checkpoint")
    line_chart(os.path.join(PLOTS, "val_metric_curves.svg"), "Validation metrics per epoch - selected run",
               [("val accuracy", list(zip(ep, [h["val_accuracy"] for h in best_hist]))),
                ("val macro-F1", list(zip(ep, [h["val_macro_f1"] for h in best_hist])))],
               "epoch", "score", marker_x=best_rec["best_epoch"], marker_label="selected checkpoint")
    # all grid runs on one chart: validation loss
    line_chart(os.path.join(PLOTS, "grid_val_loss.svg"), "Validation loss for every grid run",
               [(f"lr={r['lr']} L2={r['l2']:g}", [(h["epoch"], h["val_loss"]) for h in hist])
                for r, _, hist in sorted(runs, key=lambda x: x[0]["val_loss"])[:4]],
               "epoch", "validation BCE")

    _, peak = tracemalloc.get_traced_memory()
    ckpt_mb = os.path.getsize(os.path.join(CKPT, "logreg_best.json")) / 1e6
    vec_mb = os.path.getsize(os.path.join(CKPT, "vectorizer.json")) / 1e6
    accs = [r["val_accuracy"] for r in seed_runs]
    mean = sum(accs) / len(accs)
    std = (sum((a - mean) ** 2 for a in accs) / (len(accs) - 1)) ** 0.5 if len(accs) > 1 else 0.0
    save_json({
        "run_id": run_id, "hardware": hardware(),
        "data": {"train": len(ytr), "val": len(yva)},
        "vectorizer": {**vcfg, "vocabulary_size": vec.size, "mean_nonzeros_per_doc": round(nnz, 1),
                       "val_oov_token_rate": round(oov, 4), "feature_extraction_seconds": round(feat_time, 1)},
        "baselines_val": {"majority": short(maj_rep), "naive_bayes": short(nb_rep)},
        "grid": [r for r, _, _ in runs],
        "selection_rule": "lowest validation BCE loss over grid runs; within a run, the epoch with lowest validation loss (early stopping, patience %d)" % lcfg["early_stopping_patience"],
        "selected": best_rec,
        "seed_variability_val": {"runs": seed_runs, "accuracy_mean": round(mean, 4), "accuracy_std": round(std, 4)},
        "parameters": {"logreg_trainable": best_model.n_params, "naive_bayes": nb.n_params},
        "sizes_mb": {"logreg_checkpoint": round(ckpt_mb, 2), "vectorizer": round(vec_mb, 2)},
        "peak_python_memory_mb": round(peak / 1e6, 1),
        "total_training_seconds_all_runs": round(sum(r["train_seconds"] for r, _, _ in runs)
                                                 + sum(r["train_seconds"] for r in seed_runs), 1),
    }, RESULTS, "train_summary.json")
    print(f"\nSeeds {lcfg['seeds_for_variability']}: val accuracy {mean:.4f} ± {std:.4f}")
    print("Done. Now run: python3 evaluate.py")


if __name__ == "__main__":
    main()
