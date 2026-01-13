from pathlib import Path
import argparse
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from problem_classification_pl.utils.config import load_yaml

ROOT = Path(__file__).resolve().parents[3]
CFG = load_yaml(ROOT / "configs" / "data.yaml")

LABEL_COLS = CFG["label_cols"]


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@torch.inference_mode()
def predict(texts, model_dir: Path, threshold: float, max_len: int):
    device = pick_device()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()

    enc = tokenizer(
        texts,
        truncation=True,
        padding=True,
        max_length=max_len,
        return_tensors="pt",
    )
    enc = {k: v.to(device) for k, v in enc.items()}
    logits = model(**enc).logits.detach().cpu().numpy()
    probs = sigmoid(logits)
    preds = (probs >= threshold).astype(int)
    return probs, preds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", type=str, default="herbert-base")
    parser.add_argument("--model_dir", type=str, default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max_length", type=int, default=256)
    args = parser.parse_args()

    if args.model_dir is None:
        model_dir = ROOT / "models" / args.run_name
    else:
        model_dir = Path(args.model_dir)

    sample_texts = [
        "Na osiedlu nie ma gdzie parkować, zastawiają chodniki.",
        "Śmieci nie zostały odebrane już trzeci tydzień.",
        "W nocy jest straszny hałas pod blokiem, imprezy codziennie.",
        "Dziura w drodze i brak oświetlenia na ulicy.",
        "Biegają agresywne psy bez smyczy po parku.",
        "Nie wiem do kogo to zgłosić, ogólnie słabo jest.",
    ]

    probs, preds = predict(sample_texts, model_dir=model_dir, threshold=args.threshold, max_len=args.max_length)

    print(f"[INFO] model_dir={model_dir} | threshold={args.threshold}")

    for t, p_row, y_row in zip(sample_texts, probs, preds):
        chosen = [(lab, float(p)) for lab, p, y in zip(LABEL_COLS, p_row, y_row) if y == 1]
        chosen = sorted(chosen, key=lambda x: x[1], reverse=True)

        print("\nTEXT:", t)
        if not chosen:
            top = sorted([(lab, float(p)) for lab, p in zip(LABEL_COLS, p_row)], key=lambda x: x[1], reverse=True)[:3]
            print(f"-> brak etykiety przy progu {args.threshold}, TOP3:", top)
        else:
            print("-> etykiety:", chosen)


if __name__ == "__main__":
    main()
