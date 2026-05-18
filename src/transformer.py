import time

from sklearn.metrics import accuracy_score, f1_score
from transformers import pipeline


def run_transformer(texts_test, y_test):
    t0 = time.time()
    clf = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
    )

    results = clf(list(texts_test), truncation=True, max_length=128)
    y_pred = [1 if r["label"] == "NEGATIVE" else 0 for r in results]
    t_elapsed = time.time() - t0

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="macro")

    print("Pretrained transformer (zero-shot)")
    print(f"  accuracy : {acc:.3f}")
    print(f"  macro-F1 : {f1:.3f}")
    print(f"  time     : {t_elapsed:.2f}s")

    return y_pred, acc, f1, t_elapsed
