from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import multilabel_confusion_matrix, classification_report
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from problem_classification_pl.utils.config import load_yaml


ROOT = Path(__file__).resolve().parents[3]
CFG = load_yaml(ROOT / "configs" / "data.yaml")

try:
    TRAIN_CFG = load_yaml(ROOT / "configs" / "train.yaml")
    REPORTS_SUBDIR = TRAIN_CFG.get("artifacts", {}).get("reports_dir", "reports")
except Exception:
    REPORTS_SUBDIR = "reports"

TEXT_COL = CFG["text_col"]
LABEL_COLS = CFG["label_cols"]

PROCESSED_DIR = ROOT / "data" / "processed" / CFG.get("processed_subdir", "bert")
TEST_PATH = PROCESSED_DIR / "test.csv"

REPORTS_DIR = ROOT / REPORTS_SUBDIR
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main(model_dir: Path, run_name: str, threshold: float = 0.5, batch_size: int = 16, max_length: int = 256):
    df = pd.read_csv(TEST_PATH)
    y_true = df[LABEL_COLS].values.astype(int)
    texts = df[TEXT_COL].astype(str).tolist()

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()

    device = pick_device()
    model.to(device)
    print(f"[INFO] device={device} | test_size={len(df)} | threshold={threshold}")
    print(f"[INFO] model_dir={model_dir}")

    all_logits = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            enc = tokenizer(
                batch_texts,
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc)
            all_logits.append(out.logits.detach().cpu().numpy())

    logits = np.vstack(all_logits)
    probs = sigmoid(logits)
    y_pred = (probs >= threshold).astype(int)

    report_txt = classification_report(y_true, y_pred, target_names=LABEL_COLS, zero_division=0)
    print("\n=== CLASSIFICATION REPORT (per label) ===")
    print(report_txt)

    report_path = REPORTS_DIR / f"{run_name}_classification_report.txt"
    report_path.write_text(report_txt, encoding="utf-8")

    mcm = multilabel_confusion_matrix(y_true, y_pred)
    rows = []
    for i, lab in enumerate(LABEL_COLS):
        tn, fp, fn, tp = mcm[i].ravel()
        rows.append({"label": lab, "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)})

    conf_df = pd.DataFrame(rows)
    conf_path = REPORTS_DIR / f"{run_name}_confusion_per_label.csv"
    conf_df.to_csv(conf_path, index=False)

    subset_acc = float((y_pred == y_true).all(axis=1).mean())
    metrics = {
        "run_name": run_name,
        "model_dir": str(model_dir),
        "threshold": threshold,
        "subset_acc": subset_acc,
        "num_samples": int(len(df)),
    }
    metrics_path = REPORTS_DIR / f"{run_name}_test_metrics.json"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n[INFO] Zapisano:")
    print(" -", report_path)
    print(" -", conf_path)
    print(" -", metrics_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", type=str, default="herbert-base")
    parser.add_argument("--model_dir", type=str, default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=256)
    args = parser.parse_args()

    if args.model_dir is None:
        model_dir = ROOT / "models" / args.run_name
    else:
        model_dir = Path(args.model_dir)

    main(model_dir=model_dir, run_name=args.run_name, threshold=args.threshold, batch_size=args.batch_size, max_length=args.max_length)
