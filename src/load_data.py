import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

MIRRORS = [
    "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv",
    "https://raw.githubusercontent.com/mohitgupta-omg/Kaggle-SMS-Spam-Collection-Dataset-/master/spam.csv",
]


def download_sms(target: Path) -> bool:
    if target.exists() and target.stat().st_size > 50 * 1024:
        return True
    for mirror in MIRRORS:
        req = urllib.request.Request(mirror, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req) as response:
                target.write_bytes(response.read())
                return True
        except Exception as e:
            print(f"Failed to download from {mirror}: {e}")
    return False


def load_sms(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", header=None, names=["label", "text"], encoding="latin-1")
    df["y"] = df["label"].map({"ham": 0, "spam": 1})
    return df[["text", "y"]].dropna()


def get_splits(df: pd.DataFrame, seed: int = 42):
    return train_test_split(
        df["text"].tolist(),
        df["y"].tolist(),
        test_size=0.2,
        random_state=seed,
        stratify=df["y"],
    )
