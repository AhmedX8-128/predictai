import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api import storage
from api.main import app
from src.model.evaluate import metrics

READING = json.loads((Path(__file__).resolve().parents[1] / "examples/reading.json").read_text())


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "test.db")
    with TestClient(app) as client:
        yield client


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_saved_readings(client):
    first = client.post("/predict", json=READING).json()
    assert first["alert"] and first["failure_probability"] == pytest.approx(0.81)
    second = client.post("/predict", json={**READING, "tool_wear_min": 20}).json()
    assert client.get("/machines").json()[0]["id"] == second["reading_id"]
    rows = client.get("/machines/M-002/readings?limit=1").json()
    assert [row["id"] for row in rows] == [second["reading_id"]]
    assert len(client.get("/machines/M-002/readings").json()) == 2


def test_stateless_prediction(client):
    response = client.post("/predict", json={**READING, "machine_id": None})
    assert response.status_code == 200 and "reading_id" not in response.json()
    assert client.get("/machines").json() == []


@pytest.mark.parametrize("change", [{"machine_id": "../test"}, {"product_type": "X"},
                                    {"torque_nm": -1}, {"air_temperature_k": 0}])
def test_validation(client, change):
    assert client.post("/predict", json={**READING, **change}).status_code == 422
    assert client.get("/machines").json() == []


def test_threshold_is_strict():
    import numpy as np

    result = metrics([0, 1], np.array([0.30, 0.31]), 0.30)
    assert result["false_alerts"] == 0 and result["detected"] == 1
