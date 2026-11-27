"""Step 4 - command-line inference with a full explanation of the prediction.

    python3 predict.py "The plot was dull and the acting was not good."
    python3 predict.py              # interactive mode, empty line to quit
"""

import sys

from sentiment.inference import SentimentModel, format_explanation


def show(model, text):
    r = model.explain(text)
    print(f"\n>>> {r['label'].upper()}  (P(positive) = {r['probability']:.3f})\n")
    print(format_explanation(r), "\n")


def main():
    model = SentimentModel()
    if len(sys.argv) > 1:
        show(model, " ".join(sys.argv[1:]))
        return
    print("Movie review sentiment classifier. Empty line to quit.")
    while True:
        text = input("\nReview> ").strip()
        if not text:
            break
        show(model, text)


if __name__ == "__main__":
    main()
