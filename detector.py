# detector.py
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import threading
import pandas as pd

# Load model once globally
MODEL_NAME = "roberta-base-openai-detector"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()

# Thread-safe result storage
results_df = pd.DataFrame(columns=["Text", "Human %", "AI %", "Prediction"])
_results_lock = threading.Lock()

def detect_ai(text: str):
    """Detects whether text is human-written or AI-generated."""
    text = (text or "").strip()
    if not text:
        return {"error": "No text provided"}

    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0]

    human_score = float(probs[0]) * 100.0
    ai_score = float(probs[1]) * 100.0
    prediction = "AI-generated" if ai_score > human_score else "Human-written"

    row = {
        "Text": text[:300],
        "Human %": round(human_score, 2),
        "AI %": round(ai_score, 2),
        "Prediction": prediction,
    }
    global results_df
    with _results_lock:
        results_df = pd.concat([results_df, pd.DataFrame([row])], ignore_index=True)

    return {"prediction": prediction, "human": round(human_score, 2), "ai": round(ai_score, 2)}

def export_results_csv(path="detections.csv"):
    with _results_lock:
        results_df.to_csv(path, index=False)
    return path
