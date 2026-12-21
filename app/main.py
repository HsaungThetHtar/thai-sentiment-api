"""
Thai sentiment API.

    uvicorn app.main:app --reload
    curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
         -d '{"text": "อร่อยมาก ชอบมากเลย"}'
"""
import time
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "model.joblib"
LABEL_NAMES = {
    "pos": {"en": "positive", "th": "เชิงบวก"},
    "neu": {"en": "neutral", "th": "กลางๆ"},
    "neg": {"en": "negative", "th": "เชิงลบ"},
    "q": {"en": "question", "th": "คำถาม"},
}

app = FastAPI(
    title="Thai Sentiment API",
    description="Classifies Thai text as positive, neutral, negative or a question.",
    version="1.0.0",
)
_model = None


def get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise RuntimeError("Model not found. Run `python train.py` first.")
        _model = joblib.load(MODEL_PATH)
    return _model


class TextIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000, examples=["อร่อยมาก ชอบมากเลย"])


class BatchIn(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=100)


class Prediction(BaseModel):
    label: str
    label_en: str
    label_th: str
    confidence: float  # relative score from the model, not a calibrated probability
    scores: dict[str, float]


def _predict(texts: list[str]) -> list[Prediction]:
    model = get_model()
    classes = list(model.classes_)
    z = model.decision_function(texts)
    z = z - z.max(axis=1, keepdims=True)
    probs = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    out = []
    for p in probs:
        best = int(p.argmax())
        label = classes[best]
        out.append(Prediction(
            label=label,
            label_en=LABEL_NAMES[label]["en"],
            label_th=LABEL_NAMES[label]["th"],
            confidence=round(float(p[best]), 4),
            scores={c: round(float(v), 4) for c, v in zip(classes, p)},
        ))
    return out


@app.get("/health")
def health():
    get_model()
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(body: TextIn):
    return _predict([body.text])[0]


@app.post("/predict/batch")
def predict_batch(body: BatchIn):
    texts = [t[:2000] for t in body.texts]
    start = time.perf_counter()
    preds = _predict(texts)
    return {"predictions": preds, "milliseconds": round((time.perf_counter() - start) * 1000, 1)}
