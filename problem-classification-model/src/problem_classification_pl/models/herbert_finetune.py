from __future__ import annotations

from typing import List, Dict, Any, Callable, Optional
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)

from sklearn.metrics import f1_score, precision_score, recall_score, hamming_loss, jaccard_score


class MultiLabelTextDataset(Dataset):
    def __init__(self, df: pd.DataFrame, text_col: str, label_cols: List[str], tokenizer, max_length: int = 256):
        self.texts = df[text_col].astype(str).tolist()
        self.labels = df[label_cols].values.astype(np.float32)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_length,
            padding=False,   # padding zrobi collator (poniżej)
        )
        enc["labels"] = torch.tensor(self.labels[idx], dtype=torch.float32)
        return enc


class MultiLabelDataCollator:
    """
    Collator pod multi-label:
    - stackuje labels w tensor (B, num_labels)
    - robi padding tokenów
    """
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        labels = torch.stack([f["labels"] for f in features])
        for f in features:
            f.pop("labels")

        batch = self.tokenizer.pad(
            features,
            padding=True,
            return_tensors="pt",
        )
        batch["labels"] = labels
        return batch


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def make_compute_metrics(threshold: float = 0.5) -> Callable:
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        probs = _sigmoid(logits)
        preds = (probs >= threshold).astype(int)
        y_true = labels.astype(int)

        f1_micro = f1_score(y_true, preds, average="micro", zero_division=0)
        f1_macro = f1_score(y_true, preds, average="macro", zero_division=0)
        f1_weighted = f1_score(y_true, preds, average="weighted", zero_division=0)

        precision_micro = precision_score(y_true, preds, average="micro", zero_division=0)
        recall_micro = recall_score(y_true, preds, average="micro", zero_division=0)

        subset_acc = (preds == y_true).all(axis=1).mean()
        ham = hamming_loss(y_true, preds)
        jac = jaccard_score(y_true, preds, average="samples", zero_division=0)

        return {
            "f1_micro": float(f1_micro),
            "f1_macro": float(f1_macro),
            "f1_weighted": float(f1_weighted),
            "precision_micro": float(precision_micro),
            "recall_micro": float(recall_micro),
            "subset_acc": float(subset_acc),
            "hamming_loss": float(ham),
            "jaccard_samples": float(jac),
        }

    return compute_metrics


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train_herbert_multilabel(
    train_df: pd.DataFrame,
    dev_df: pd.DataFrame,
    text_col: str,
    label_cols: List[str],
    model_name: str,
    output_dir: str,
    max_length: int = 256,
    lr: float = 2e-5,
    batch_size: int = 8,
    num_epochs: int = 4,
    weight_decay: float = 0.01,
    seed: int = 42,
    threshold: float = 0.5,
    fp16: bool = False,
) -> Dict[str, Any]:
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    id2label = {i: lab for i, lab in enumerate(label_cols)}
    label2id = {lab: i for i, lab in enumerate(label_cols)}

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(label_cols),
        problem_type="multi_label_classification",
        id2label=id2label,
        label2id=label2id,
    )

    train_ds = MultiLabelTextDataset(train_df, text_col, label_cols, tokenizer, max_length=max_length)
    dev_ds = MultiLabelTextDataset(dev_df, text_col, label_cols, tokenizer, max_length=max_length)

    collator = MultiLabelDataCollator(tokenizer)

    args = TrainingArguments(
        output_dir=output_dir,
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=num_epochs,
        weight_decay=weight_decay,

        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1_micro",
        greater_is_better=True,

        seed=seed,
        fp16=fp16,
        logging_steps=25,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        data_collator=collator,
        compute_metrics=make_compute_metrics(threshold=threshold),
    )

    device = pick_device()
    print(f"[INFO] device = {device}")

    trainer.train()

    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    metrics = trainer.evaluate()
    return {
        "output_dir": output_dir,
        "metrics": metrics,
    }
