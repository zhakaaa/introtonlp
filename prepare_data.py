"""Step 1 - download IMDB, clean duplicates, create train / validation / test splits.

    python3 prepare_data.py

Source: IMDB Large Movie Review Dataset v1.0 (Maas et al., ACL 2011),
fetched as JSON from the Hugging Face mirror `stanfordnlp/imdb` (same 25k/25k
official train/test split as the original archive). Raw files are cached in data/raw/.

Outputs
  data/processed/{train,val,test}.jsonl   {"id", "text", "label"}  label 1 = positive
  results/dataset_stats.json              sizes, class balance, lengths, removed duplicates
  results/plots/class_distribution.svg, results/plots/length_distribution.svg

Leakage prevention
  * the official test set is kept intact as the held-out test set (IMDB guarantees
    that train and test reviews come from disjoint sets of movies);
  * exact duplicates (after lowercasing and stripping non-alphanumerics) are removed
    inside each split, and any val/test review that also appears in train is dropped;
  * near-duplicates (Jaccard similarity of word 5-gram shingles >= 0.8, found with
    MinHash + LSH) between train and val/test are dropped as well;
  * the validation set is carved out of the official TRAIN split only.
"""

import json
import os
import random
import re
import statistics
import subprocess
import time
import urllib.error
import urllib.request
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from sentiment.plots import bar_chart

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "processed")
RES = os.path.join(ROOT, "results")
API = ("https://datasets-server.huggingface.co/rows?dataset=stanfordnlp/imdb"
       "&config=plain_text&split={split}&offset={offset}&length=100")


# ------------------------------------------------------------------ download

def _get_json(url):
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            return json.load(r)
    except urllib.error.URLError as e:
        # python.org builds on macOS ship without root certificates
        # ("Install Certificates.command"); fall back to the system curl.
        if "CERTIFICATE_VERIFY_FAILED" not in str(e):
            raise
        out = subprocess.run(["curl", "-sSf", "--max-time", "60", url],
                             capture_output=True, check=True).stdout
        return json.loads(out)


def _fetch_page(split, offset):
    url = API.format(split=split, offset=offset)
    for attempt in range(8):
        try:
            rows = _get_json(url)["rows"]
            return [(row["row_idx"], row["row"]["text"], row["row"]["label"]) for row in rows]
        except Exception:
            time.sleep(min(30, 2 ** attempt))
    raise RuntimeError(f"failed to download {split} offset {offset}")


def download(split, n_rows=25_000):
    path = os.path.join(RAW, f"imdb_{split}.jsonl")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        if len(rows) == n_rows:
            return rows
    print(f"Downloading {split} ({n_rows} reviews)...")
    with ThreadPoolExecutor(max_workers=6) as ex:
        pages = list(ex.map(lambda o: _fetch_page(split, o), range(0, n_rows, 100)))
    rows = [{"id": f"{split}_{i}", "text": t, "label": y} for page in pages for i, t, y in page]
    rows.sort(key=lambda r: int(r["id"].split("_")[1]))
    assert len(rows) == n_rows, len(rows)
    os.makedirs(RAW, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows


# ------------------------------------------------------------------ duplicates

_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_WORD = re.compile(r"[a-z0-9]+")


def exact_key(text):
    return _NON_ALNUM.sub("", text.lower())


def minhash(text, masks, k=5):
    words = _WORD.findall(text.lower())
    shingles = {zlib.crc32(" ".join(words[i:i + k]).encode()) for i in range(max(1, len(words) - k + 1))}
    return [min(h ^ m for h in shingles) for m in masks], shingles


def near_duplicates(train, others, threshold, n_hash=24, bands=8, seed=0):
    """Return ids in `others` that have a near-duplicate (Jaccard >= threshold) in train."""
    rng = random.Random(seed)
    masks = [rng.getrandbits(32) for _ in range(n_hash)]
    r = n_hash // bands
    buckets = defaultdict(list)
    shingle_sets = {}
    for doc in train:
        sig, sh = minhash(doc["text"], masks)
        shingle_sets[doc["id"]] = sh
        for b in range(bands):
            buckets[(b, tuple(sig[b * r:(b + 1) * r]))].append(doc["id"])
    flagged = {}
    for doc in others:
        sig, sh = minhash(doc["text"], masks)
        cands = set()
        for b in range(bands):
            cands.update(buckets.get((b, tuple(sig[b * r:(b + 1) * r])), ()))
        for cid in cands:
            other = shingle_sets[cid]
            jac = len(sh & other) / len(sh | other)
            if jac >= threshold:
                flagged[doc["id"]] = (cid, round(jac, 3))
                break
    return flagged


def dedupe_within(rows):
    seen, out, removed = set(), [], 0
    for r in rows:
        k = exact_key(r["text"])
        if k in seen:
            removed += 1
            continue
        seen.add(k)
        out.append(r)
    return out, removed


# ------------------------------------------------------------------ main

def stratified_split(rows, frac, seed):
    rng = random.Random(seed)
    train, val = [], []
    for label in (0, 1):
        group = [r for r in rows if r["label"] == label]
        rng.shuffle(group)
        n_val = round(len(group) * frac)
        val += group[:n_val]
        train += group[n_val:]
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def describe(rows):
    lengths = [len(_WORD.findall(r["text"].lower())) for r in rows]
    pos = sum(r["label"] for r in rows)
    return {"n": len(rows), "positive": pos, "negative": len(rows) - pos,
            "positive_share": round(pos / len(rows), 4),
            "words_mean": round(statistics.mean(lengths), 1),
            "words_median": statistics.median(lengths),
            "words_min": min(lengths), "words_max": max(lengths),
            "words_p95": sorted(lengths)[int(0.95 * len(lengths))],
            "empty_texts": sum(1 for r in rows if not r["text"].strip())}


def main():
    cfg = json.load(open(os.path.join(ROOT, "config.json")))
    seed, dcfg = cfg["seed"], cfg["data"]
    t0 = time.time()
    official_train, official_test = download("train"), download("test")
    stats = {"source": dcfg["source"], "official": {"train": describe(official_train),
                                                    "test": describe(official_test)}}

    # 1) exact duplicates inside each official split
    train_all, dup_train = dedupe_within(official_train)
    test, dup_test = dedupe_within(official_test)

    # 2) validation split from TRAIN only (stratified by label)
    train, val = stratified_split(train_all, dcfg["val_fraction"], seed)

    # 3) cross-split exact duplicates
    train_keys = {exact_key(r["text"]) for r in train}
    val_keys = {exact_key(r["text"]) for r in val}
    n_val0, n_test0 = len(val), len(test)
    val = [r for r in val if exact_key(r["text"]) not in train_keys]
    test = [r for r in test if exact_key(r["text"]) not in train_keys | val_keys]
    exact_cross = {"val_vs_train": n_val0 - len(val), "test_vs_train_val": n_test0 - len(test)}

    # 4) cross-split near-duplicates (MinHash LSH)
    print("Searching near-duplicates (MinHash + LSH)...")
    thr = dcfg["near_duplicate_jaccard"]
    nd_val = near_duplicates(train, val, thr, seed=seed)
    nd_test = near_duplicates(train + val, test, thr, seed=seed)
    val = [r for r in val if r["id"] not in nd_val]
    test = [r for r in test if r["id"] not in nd_test]

    stats["removed"] = {
        "exact_duplicates_within_official_train": dup_train,
        "exact_duplicates_within_official_test": dup_test,
        "exact_duplicates_across_splits": exact_cross,
        "near_duplicates_across_splits": {"val_vs_train": len(nd_val), "test_vs_train_val": len(nd_test)},
        "near_duplicate_examples": [{"removed": k, "matches": v[0], "jaccard": v[1]}
                                    for k, v in list(nd_test.items())[:5]],
    }
    stats["splits"] = {"train": describe(train), "val": describe(val), "test": describe(test)}
    stats["split_rule"] = (f"val = stratified {dcfg['val_fraction']:.0%} of the de-duplicated official train "
                           f"split (seed {seed}); test = official test split minus duplicates of train/val")
    stats["prepare_seconds"] = round(time.time() - t0, 1)

    os.makedirs(OUT, exist_ok=True)
    for name, rows in (("train", train), ("val", val), ("test", test)):
        with open(os.path.join(OUT, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.makedirs(os.path.join(RES, "plots"), exist_ok=True)
    with open(os.path.join(RES, "dataset_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    s = stats["splits"]
    bar_chart(os.path.join(RES, "plots", "class_distribution.svg"), "Reviews per split and class",
              [(f"{n} · {c}", s[n][c]) for n in ("train", "val", "test") for c in ("negative", "positive")],
              "number of reviews")
    edges = [0, 100, 200, 300, 400, 600, 800, 1200, 100_000]
    lens = [len(_WORD.findall(r["text"].lower())) for r in train]
    hist = [(f"{a}-{b - 1}" if b < 100_000 else f"{a}+", sum(a <= x < b for x in lens))
            for a, b in zip(edges, edges[1:])]
    bar_chart(os.path.join(RES, "plots", "length_distribution.svg"), "Review length (words), training split",
              hist, "number of training reviews")

    for name in ("train", "val", "test"):
        d = s[name]
        print(f"{name:5}  n={d['n']:6}  pos={d['positive']:6}  neg={d['negative']:6}  mean words={d['words_mean']}")
    print(json.dumps(stats["removed"], indent=2))


if __name__ == "__main__":
    main()
