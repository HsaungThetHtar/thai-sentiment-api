from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_predict_shape():
    r = client.post("/predict", json={"text": "อร่อยมาก ชอบมากเลย"})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] in {"pos", "neu", "neg", "q"}
    assert set(body["scores"]) == {"pos", "neu", "neg", "q"}
    assert abs(sum(body["scores"].values()) - 1) < 1e-3
    assert 0 <= body["confidence"] <= 1


def test_clear_examples():
    # "Very delicious, I really like it" -> positive
    assert client.post("/predict", json={"text": "อร่อยมาก ชอบมากเลย"}).json()["label"] == "pos"
    # "Terrible service, never coming back" -> negative
    assert client.post("/predict", json={"text": "บริการแย่มาก ไม่มาอีกแล้ว"}).json()["label"] == "neg"


def test_empty_text_rejected():
    assert client.post("/predict", json={"text": ""}).status_code == 422


def test_too_long_text_rejected():
    assert client.post("/predict", json={"text": "ก" * 2001}).status_code == 422


def test_batch():
    r = client.post("/predict/batch", json={"texts": ["อร่อยมาก", "แย่มาก", "ราคาเท่าไหร่คะ"]})
    assert r.status_code == 200
    assert len(r.json()["predictions"]) == 3


def test_batch_limit():
    assert client.post("/predict/batch", json={"texts": ["ดี"] * 101}).status_code == 422
