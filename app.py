"""Live demo - minimal desktop interface (tkinter, part of the Python standard library).

    python3 app.py

Type or paste any movie review; the window shows every pipeline step:
preprocessing -> tokens -> token IDs -> TF-IDF -> weights -> logit -> probability.
"""

import tkinter as tk
from tkinter import scrolledtext

from sentiment.inference import SentimentModel, format_explanation

GREEN, RED, GREY = "#1f8a4c", "#c0392b", "#52514e"
EXAMPLES = [
    "One of the best films I have seen in years. The acting is superb and the story kept me hooked.",
    "I really wanted to like it, but the plot was dull and the ending made no sense.",
    "Not bad at all - not a masterpiece either, but worth watching once.",
]


def main():
    model = SentimentModel()
    root = tk.Tk()
    root.title("Movie review sentiment - TF-IDF + logistic regression")
    root.geometry("900x760")

    tk.Label(root, text="Movie review:", font=("Helvetica", 14)).pack(anchor="w", padx=12, pady=(12, 4))
    entry = tk.Text(root, height=5, wrap="word", font=("Helvetica", 13))
    entry.pack(fill="x", padx=12)
    entry.insert("1.0", EXAMPLES[1])

    result = tk.Label(root, text="", font=("Helvetica", 18, "bold"))
    meter = tk.Canvas(root, height=14, highlightthickness=0, bg="#eeeeee")
    details = scrolledtext.ScrolledText(root, wrap="none", font=("Menlo", 11))

    def analyze(_=None):
        text = entry.get("1.0", "end").strip()
        if not text:
            return "break"
        r = model.explain(text)
        p = r["probability"]
        result.config(text=f"{r['label'].upper()}   P(positive) = {p:.3f}",
                      fg=GREEN if r["label"] == "positive" else RED)
        meter.delete("all")
        w = meter.winfo_width()
        meter.create_rectangle(0, 0, w * p, 14, fill=GREEN, width=0)
        meter.create_rectangle(w * p, 0, w, 14, fill=RED, width=0)
        meter.create_line(w / 2, 0, w / 2, 14, fill="white", width=2)
        details.delete("1.0", "end")
        details.insert("1.0", format_explanation(r, k=15))
        return "break"

    def load_example(i):
        entry.delete("1.0", "end")
        entry.insert("1.0", EXAMPLES[i])
        analyze()

    bar = tk.Frame(root)
    bar.pack(fill="x", padx=12, pady=8)
    tk.Button(bar, text="Classify", command=analyze).pack(side="left")
    tk.Button(bar, text="Clear", command=lambda: entry.delete("1.0", "end")).pack(side="left", padx=6)
    for i in range(len(EXAMPLES)):
        tk.Button(bar, text=f"Example {i + 1}", command=lambda i=i: load_example(i)).pack(side="left", padx=2)
    tk.Label(bar, text="Ctrl/Cmd+Enter = classify", fg=GREY).pack(side="right")

    result.pack(anchor="w", padx=12)
    meter.pack(fill="x", padx=12, pady=(4, 8))
    details.pack(fill="both", expand=True, padx=12, pady=(0, 12))
    entry.bind("<Control-Return>", analyze)
    entry.bind("<Command-Return>", analyze)
    root.after(150, analyze)
    root.mainloop()


if __name__ == "__main__":
    main()
