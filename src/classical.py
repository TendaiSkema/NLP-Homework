import time

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score


def run_classical(texts_train, texts_test, y_train, y_test):
    t0 = time.time()
    vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
    X_train = vec.fit_transform(texts_train)
    X_test = vec.transform(texts_test)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    t_elapsed = time.time() - t0

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="macro")

    print("Classical baseline")
    print(f"  accuracy : {acc:.3f}")
    print(f"  macro-F1 : {f1:.3f}")
    print(f"  time     : {t_elapsed:.2f}s")
    print()
    print(classification_report(y_test, y_pred, target_names=["ham", "spam"]))

    return y_pred, acc, f1, t_elapsed
