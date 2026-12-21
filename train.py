"""
Train and evaluate a Thai sentiment classifier on the Wisesight corpus.

Labels: pos (positive), neu (neutral), neg (negative), q (question).
Thai is written without spaces between words, so the model reads overlapping
character chunks (2-4 characters) instead of needing a word segmenter.

Run:  python train.py
Writes: model/model.joblib and model/metrics.json
"""
import json
import time
import urllib.request
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

BASE = "https://raw.githubusercontent.com/PyThaiNLP/wisesight-sentiment/master/kaggle-competition/"
FILES = ["train.txt", "train_label.txt", "test.txt", "test_label.txt"]
HERE = Path(__file__).parent
DATA = HERE / "data"
MODEL = HERE / "model"
LABELS = ["pos", "neu", "neg", "q"]


def download():
    DATA.mkdir(exist_ok=True)
    for f in FILES:
        path = DATA / f
        if not path.exists():
            urllib.request.urlretrieve(BASE + f, path)


def read(name):
    return [line.rstrip("\n") for line in open(DATA / name, encoding="utf-8")]


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def build(clf):
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2,
                        sublinear_tf=True, max_features=300_000),
        clf,
    )


def main():
    download()
    X_train, y_train = read("train.txt"), read("train_label.txt")
    X_test, y_test = read("test.txt"), read("test_label.txt")
    assert len(X_train) == len(y_train) and len(X_test) == len(y_test)

    majority = Counter(y_train).most_common(1)[0][0]
    results = {
        "train_messages": len(X_train),
        "test_messages": len(X_test),
        "test_label_counts": dict(Counter(y_test)),
        "baseline_always_" + majority: {
            "accuracy": accuracy_score(y_test, [majority] * len(y_test)),
            "macro_f1": f1_score(y_test, [majority] * len(y_test), average="macro"),
        },
    }

    # A simpler model for comparison
    lr = build(LogisticRegression(max_iter=2000, C=4, class_weight="balanced")).fit(X_train, y_train)
    pred = lr.predict(X_test)
    results["logistic_regression"] = {"accuracy": accuracy_score(y_test, pred),
                                      "macro_f1": f1_score(y_test, pred, average="macro")}

    # Final model: linear SVM. It has no built-in probabilities, so the API
    # turns its decision scores into relative confidence scores with a softmax.
    t0 = time.time()
    model = build(LinearSVC(C=0.5, class_weight="balanced")).fit(X_train, y_train)
    train_seconds = time.time() - t0
    pred = model.predict(X_test)
    scores = softmax(model.decision_function(X_test))
    report = classification_report(y_test, pred, labels=LABELS, output_dict=True, zero_division=0)
    results["final_model"] = {
        "name": "char 2-4 gram TF-IDF + linear SVM",
        "accuracy": accuracy_score(y_test, pred),
        "macro_f1": f1_score(y_test, pred, average="macro"),
        "per_label": {k: {m: round(report[k][m], 3) for m in ("precision", "recall", "f1-score")}
                      for k in LABELS},
        "confusion_matrix": {"labels": LABELS,
                             "rows_true_cols_pred": confusion_matrix(y_test, pred, labels=LABELS).tolist()},
        "train_seconds": round(train_seconds, 1),
    }
    # How often the model is right when its top score is high
    conf = scores.max(axis=1)
    correct = np.array(pred) == np.array(y_test)
    for t in (0.4, 0.5):
        mask = conf >= t
        results["final_model"][f"top_score_at_least_{t}"] = {"share_of_messages": float(mask.mean()),
                                                             "accuracy": float(correct[mask].mean())}

    MODEL.mkdir(exist_ok=True)
    joblib.dump(model, MODEL / "model.joblib", compress=3)

    def rnd(o):
        if isinstance(o, dict):
            return {k: rnd(v) for k, v in o.items()}
        if isinstance(o, float):
            return round(o, 4)
        return o
    (MODEL / "metrics.json").write_text(json.dumps(rnd(results), indent=2))
    print(json.dumps(rnd(results), indent=2))


if __name__ == "__main__":
    main()
