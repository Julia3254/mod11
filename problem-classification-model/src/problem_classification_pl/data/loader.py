from pathlib import Path
import pandas as pd
from typing import Tuple

def load_splits(root: Path, subdir: str = "bert") -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    base = root / "data" / "processed" / subdir
    train = pd.read_csv(base / "train.csv")
    dev   = pd.read_csv(base / "dev.csv")
    test  = pd.read_csv(base / "test.csv")
    return train, dev, test
