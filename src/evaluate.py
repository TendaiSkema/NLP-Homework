from pathlib import Path

import pandas as pd


def save_results(acc_cl, f1_cl, t_cl, acc_tr, f1_tr, t_tr, results_dir: Path) -> pd.DataFrame:
    results = pd.DataFrame([
        {"model": "Classical",   "accuracy": acc_cl, "macro_f1": f1_cl, "time_s": t_cl},
        {"model": "Transformer", "accuracy": acc_tr, "macro_f1": f1_tr, "time_s": t_tr},
    ])
    results_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_dir / "results.csv", index=False)
    return results


def print_disagreements(texts_test, y_test, y_pred_classical, y_pred_transformer, n=5):
    label = {0: "ham", 1: "spam"}
    df = pd.DataFrame({
        "text":        texts_test,
        "true":        [label[y] for y in y_test],
        "classical":   [label[y] for y in y_pred_classical],
        "transformer": [label[y] for y in y_pred_transformer],
    })
    disagree = df[df["classical"] != df["transformer"]]
    pd.set_option("display.max_colwidth", None)
    print(f"\n{len(disagree)} disagreements out of {len(df)} test examples\n")
    print(disagree.head(n).to_string(index=False))
