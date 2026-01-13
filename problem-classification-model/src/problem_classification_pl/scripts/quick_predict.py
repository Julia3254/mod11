from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch, json, numpy as np

MODEL_DIR = "models/problems-herbert"

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

cfg = json.load(open(f"{MODEL_DIR}/labels.json", encoding="utf-8"))
labels = cfg["label_cols"]
threshold = cfg["threshold"]
max_len = cfg["max_length"]

tok = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()

text = """Od tygodnia nie wywożą śmieci z naszego osiedla. Kontenery są przepełnione,
worki stoją obok i wszystko się rozsypuje. Jest nieprzyjemny zapach i przychodzą ptaki.
Proszę o pilną interwencję i informację, kiedy będzie odbiór odpadów."""

enc = tok(text, truncation=True, padding=True, max_length=max_len, return_tensors="pt")

with torch.no_grad():
    logits = model(**enc).logits.numpy()[0]

probs = sigmoid(logits)
prob_map = {l: float(p) for l, p in zip(labels, probs)}
chosen = [l for l, p in prob_map.items() if p >= threshold]

print("TEXT:", text)
print("LABELS:", chosen)
print("TOP:", sorted(prob_map.items(), key=lambda x: x[1], reverse=True)[:5])
