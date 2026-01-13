from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any

import pandas as pd

from problem_classification_pl.utils.config import load_yaml
from problem_classification_pl.models.herbert_finetune import train_herbert_multilabel


ROOT = Path(__file__).resolve().parents[3]

DATA_CFG = load_yaml(ROOT / "configs" / "data.yaml")
TRAIN_CFG = load_yaml(ROOT / "configs" / "train.yaml")

TEXT_COL = DATA_CFG["text_col"]
LABEL_COLS = DATA_CFG["label_cols"]
SEED = int(DATA_CFG.get("seed", 42))

PROCESSED_DIR = ROOT / "data" / "processed" / DATA_CFG.get("processed_subdir", "bert")
TRAIN_PATH = PROCESSED_DIR / "train.csv"
DEV_PATH = PROCESSED_DIR / "dev.csv"

ARTIFACTS = TRAIN_CFG.get("artifacts", {})
MODELS_DIR = ROOT / ARTIFACTS.get("models_dir", "models")
REPORTS_DIR = ROOT / ARTIFACTS.get("reports_dir", "reports")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class RunCfg:
    model_name: str
    run_name: str
    epochs: int = 4
    batch_size: int = 8
    lr: float = 2e-5
    max_length: int = 256
    weight_decay: float = 0.01
    threshold: float = 0.5
    fp16: bool = False


def parse_runs(cfg: Dict[str, Any]) -> List[RunCfg]:
    runs_raw = cfg.get("runs", [])
    if not runs_raw:
        raise ValueError("Brak listy 'runs' w configs/train.yaml")

    runs: List[RunCfg] = []
    for r in runs_raw:
        runs.append(
            RunCfg(
                run_name=r["run_name"],
                model_name=r["model_name"],
                max_length=int(r.get("max_length", 256)),
                batch_size=int(r.get("batch_size", 8)),
                epochs=int(r.get("epochs", 4)),
                lr=float(r.get("lr", 2e-5)),
                weight_decay=float(r.get("weight_decay", 0.01)),
                threshold=float(r.get("threshold", 0.5)),
                fp16=bool(r.get("fp16", False)),
            )
        )
    return runs


def main():
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(f"Brak pliku: {TRAIN_PATH}")
    if not DEV_PATH.exists():
        raise FileNotFoundError(f"Brak pliku: {DEV_PATH}")

    train_df = pd.read_csv(TRAIN_PATH)
    dev_df = pd.read_csv(DEV_PATH)

    print("[INFO] Splity:")
    print(f"  train: {len(train_df)}")
    print(f"  dev:   {len(dev_df)}")

    runs = parse_runs(TRAIN_CFG)
    summary_rows = []

    for cfg in runs:
        print(f"\n>>> Trening: {cfg.run_name} ({cfg.model_name})")

        out_dir = MODELS_DIR / cfg.run_name
        out_dir.mkdir(parents=True, exist_ok=True)

        out = train_herbert_multilabel(
            train_df=train_df,
            dev_df=dev_df,
            text_col=TEXT_COL,
            label_cols=LABEL_COLS,
            model_name=cfg.model_name,
            output_dir=str(out_dir),
            max_length=cfg.max_length,
            lr=cfg.lr,
            batch_size=cfg.batch_size,
            num_epochs=cfg.epochs,
            weight_decay=cfg.weight_decay,
            seed=SEED,
            threshold=cfg.threshold,
            fp16=cfg.fp16,
        )

        metrics = out.get("metrics", {}) or {}

        print(f"[OK] Zapisano model do: {out_dir}")

        row = {
            "run_name": cfg.run_name,
            "model_name": cfg.model_name,
            "epochs": cfg.epochs,
            "batch_size": cfg.batch_size,
            "lr": cfg.lr,
            "max_length": cfg.max_length,
            "threshold": cfg.threshold,
            "fp16": cfg.fp16,
            "output_dir": str(out_dir),

            "eval_f1_micro": metrics.get("eval_f1_micro"),
            "eval_f1_macro": metrics.get("eval_f1_macro"),
            "eval_f1_weighted": metrics.get("eval_f1_weighted"),
            "eval_precision_micro": metrics.get("eval_precision_micro"),
            "eval_recall_micro": metrics.get("eval_recall_micro"),
            "eval_subset_acc": metrics.get("eval_subset_acc"),
            "eval_hamming_loss": metrics.get("eval_hamming_loss"),
            "eval_jaccard_samples": metrics.get("eval_jaccard_samples"),
        }
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_path = REPORTS_DIR / "train_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print("\n=== Podsumowanie ===")
    print(summary_df[["run_name", "eval_f1_micro", "eval_f1_macro", "eval_subset_acc"]])
    print(f"\n[OK] Zapisano podsumowanie do: {summary_path}")


if __name__ == "__main__":
    main()
