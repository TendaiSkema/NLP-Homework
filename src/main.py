import random
from pathlib import Path

import numpy as np

from src.load_data import download_sms, get_splits, load_sms
from src.classical import run_classical
from src.transformer import run_transformer
from src.evaluate import print_disagreements, save_results

SEED = 42
DATA_DIR = Path("data/raw")
RESULTS_DIR = Path("results")


def main():
    random.seed(SEED)
    np.random.seed(SEED)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    sms_path = DATA_DIR / "sms.tsv"
    if not download_sms(sms_path):
        raise RuntimeError("Failed to download SMS dataset.")

    df = load_sms(sms_path)
    print(f"Total: {len(df):,} examples")
    print(df["y"].value_counts().rename({0: "ham", 1: "spam"}).to_string())
    print()

    X_train, X_test, y_train, y_test = get_splits(df, seed=SEED)
    print(f"train: {len(X_train):,}   test: {len(X_test):,}\n")

    y_pred_cl, acc_cl, f1_cl, t_cl = run_classical(X_train, X_test, y_train, y_test)
    print()
    y_pred_tr, acc_tr, f1_tr, t_tr = run_transformer(X_test, y_test)

    results = save_results(acc_cl, f1_cl, t_cl, acc_tr, f1_tr, t_tr, RESULTS_DIR)

    print("\n--- Comparison ---")
    print(results.to_string(index=False))

    print_disagreements(X_test, y_test, y_pred_cl, y_pred_tr)


if __name__ == "__main__":
    main()
