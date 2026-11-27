"""Loading the processed splits and the config."""

import json
import os
import platform
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "processed")
RESULTS = os.path.join(ROOT, "results")
PLOTS = os.path.join(RESULTS, "plots")
CKPT = os.path.join(ROOT, "checkpoints")


def load_config():
    with open(os.path.join(ROOT, "config.json")) as f:
        return json.load(f)


def load_split(name):
    path = os.path.join(DATA, f"{name}.jsonl")
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found - run `python3 prepare_data.py` first.")
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return [r["text"] for r in rows], [r["label"] for r in rows], [r["id"] for r in rows]


def hardware():
    cpu = platform.processor() or platform.machine()
    try:
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                             capture_output=True, text=True).stdout.strip() or cpu
    except OSError:
        pass
    return {"cpu": cpu, "machine": platform.machine(), "os": platform.platform(),
            "python": platform.python_version(), "gpu": "not used",
            "framework": "pure Python standard library (no NumPy / scikit-learn / PyTorch)"}


def save_json(obj, *path):
    full = os.path.join(*path)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
