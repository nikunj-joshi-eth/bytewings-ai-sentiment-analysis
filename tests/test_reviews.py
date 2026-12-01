from fastapi.testclient import TestClient

import api


def test_api_contract(monkeypatch):
    monkeypatch.setattr(api, "classify", lambda text: {"label": "positive", "probabilities": {"positive": 1.0}})
    client = TestClient(api.app)
    assert client.post("/predict", json={"text": "  "}).status_code == 422
    response = client.post("/predict", json={"text": "The price was good but the scent faded."})
    assert response.status_code == 200
    assert [row["aspect"] for row in response.json()["aspects"]] == ["price", "scent"]
