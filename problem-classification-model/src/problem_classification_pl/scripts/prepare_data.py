from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

from problem_classification_pl.utils.config import load_yaml

ROOT = Path(__file__).resolve().parents[3]  # problem-classification-model/
CFG_PATH = ROOT / "configs" / "data.yaml"
cfg = load_yaml(CFG_PATH)

SEED = int(cfg["seed"])
TEST_SIZE = float(cfg["test_size"])
DEV_SIZE = float(cfg["dev_size"])

TEXT_COL = cfg["text_col"]
LABEL_COLS = cfg["label_cols"]

RAW_PATH = ROOT / "data" / "raw" / cfg.get("raw_filename", "raw_dataset.csv")
OUT_DIR = ROOT / "data" / "processed" / cfg.get("processed_subdir", "bert")


def multilabel_stratified_split(df: pd.DataFrame, y: np.ndarray, test_size: float, seed: int):
    """
    Zwraca (df_a, df_b) z multilabel-stratyfikacją jeśli dostępna,
    w fallbacku: stratyfikacja po głównej etykiecie.
    """
    try:
        from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

        splitter = MultilabelStratifiedShuffleSplit(
            n_splits=1, test_size=test_size, random_state=seed
        )
        idx_a, idx_b = next(splitter.split(df, y))
        return df.iloc[idx_a].reset_index(drop=True), df.iloc[idx_b].reset_index(drop=True)

    except Exception:
        # Fallback: stratyfikuj po "głównej" klasie (argmax) – działa dobrze,
        # jeśli w praktyce masz 1 etykietę=1 na wiersz albo jedną dominującą.
        primary = y.argmax(axis=1)
        df_a, df_b = train_test_split(
            df,
            test_size=test_size,
            random_state=seed,
            stratify=primary
        )
        return df_a.reset_index(drop=True), df_b.reset_index(drop=True)


def main():
    df = pd.read_csv(RAW_PATH)

    missing = [c for c in [TEXT_COL] + LABEL_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Brakuje kolumn w CSV: {missing}")

    df[TEXT_COL] = df[TEXT_COL].astype(str).str.strip()
    df = df.dropna(subset=[TEXT_COL])
    df = df[df[TEXT_COL].str.len() > 3]
    df = df.drop_duplicates(subset=[TEXT_COL]).reset_index(drop=True)

    for col in LABEL_COLS:
        df[col] = df[col].astype(int)

    label_sum = df[LABEL_COLS].sum(axis=1)
    df = df[label_sum > 0].reset_index(drop=True)

    y = df[LABEL_COLS].values.astype(int)

    train_dev, test = multilabel_stratified_split(df, y, test_size=TEST_SIZE, seed=SEED)

    dev_rel = DEV_SIZE / (1.0 - TEST_SIZE)
    y_train_dev = train_dev[LABEL_COLS].values.astype(int)
    train, dev = multilabel_stratified_split(train_dev, y_train_dev, test_size=dev_rel, seed=SEED)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUT_DIR / "train.csv", index=False)
    dev.to_csv(OUT_DIR / "dev.csv", index=False)
    test.to_csv(OUT_DIR / "test.csv", index=False)

    print("Dane przygotowane:")
    print(f"train: {len(train)}")
    print(f"dev:   {len(dev)}")
    print(f"test:  {len(test)}")
    print(f"Zapisano do: {OUT_DIR}")


if __name__ == "__main__":
    main()
