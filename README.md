# Thai Sentiment API

A machine-learning API that reads Thai text and says whether it is **positive, neutral, negative, or a question**. It is trained on 24,063 Thai social-media messages, tested on 2,674 it never saw, and served with FastAPI and Docker.

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"text": "อร่อยมาก ชอบมากเลย"}'
```
```json
{"label": "pos", "label_en": "positive", "label_th": "เชิงบวก", "confidence": 0.9706,
 "scores": {"neg": 0.0245, "neu": 0.001, "pos": 0.9706, "q": 0.0039}}
```

## Results

On the held-out test set, the model labels **70.5%** of messages correctly, against 54.4% for always guessing "neutral", the most common label. Its macro F1, which weights all four labels equally, is 0.61.

```mermaid
xychart-beta
    title "Accuracy on 2,674 unseen messages (%)"
    x-axis ["Always 'neutral'", "Logistic regression", "Linear SVM (used)"]
    y-axis "Accuracy (%)" 0 --> 100
    bar [54.4, 68.4, 70.5]
```

| Label | Test messages | Precision | Recall | F1 |
|---|---|---|---|---|
| Positive | 478 | 0.56 | 0.49 | 0.52 |
| Neutral | 1456 | 0.76 | 0.76 | 0.76 |
| Negative | 683 | 0.72 | 0.77 | 0.74 |
| Question | 57 | 0.36 | 0.47 | 0.41 |

**Use the confidence score.** When the top score is at least 0.5 (48% of messages), the label is right 85.5% of the time. An app can act automatically on those and send the rest for a person to check.

**What it gets wrong.** Positive messages are most often mistaken for neutral ones, because much of the data is mild product talk. Questions are the hardest label: there are only 57 in the test set.

## How it works

- **No word segmentation needed.** Thai is written without spaces between words, so instead of splitting words, the model reads overlapping 2–4 character chunks (TF-IDF features).
- **Model:** a linear support vector machine with balanced class weights. Training takes about 8 seconds.
- **Scores:** the API turns the model's decision values into scores that add up to 1. They rank the labels but are not calibrated probabilities. I also tested calibrating them into true probabilities: overall accuracy rose slightly, to 72.4%, but the model then caught only 38% of positive messages and 18% of questions, so I kept the simpler version.
- **API:** FastAPI with input checks (1 to 2,000 characters; at most 100 texts per batch) and interactive docs at `/docs`. A single prediction takes about 4 ms.

## Run it

```bash
pip install -r requirements.txt
python train.py                 # downloads the data, trains, writes model/metrics.json
uvicorn app.main:app --reload   # API at http://localhost:8000, docs at /docs
pytest                          # 7 tests
```

With Docker:

```bash
docker build -t thai-sentiment .
docker run -p 8000:8000 thai-sentiment
```

### Endpoints

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/health` | | `{"status": "ok"}` |
| POST | `/predict` | `{"text": "..."}` | label, Thai and English name, confidence, all scores |
| POST | `/predict/batch` | `{"texts": ["...", "..."]}` | a list of predictions and the time taken |

## Data

[Wisesight Sentiment Corpus](https://github.com/PyThaiNLP/wisesight-sentiment) by PyThaiNLP: 26,737 Thai social-media messages, mostly about consumer products and services, from about 2016 to 2019. Public domain (CC0). This project uses its standard train and test split.

Built with AI assistance (Claude).
