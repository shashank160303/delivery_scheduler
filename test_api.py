"""pytest -q   (needs trained models: python train_models.py --quick)"""
from fastapi.testclient import TestClient
from api import app


def test_endpoints_and_assignment_integrity():
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        sc = client.get("/demo-scenario", params={"seed": 1, "n_parcels": 25, "n_couriers": 3}).json()
        assert len(sc["parcels"]) == 25 and len(sc["couriers"]) == 3
        for method in ["greedy_naive", "greedy_ml", "vrp"]:
            r = client.post("/schedule", json={**sc, "method": method, "time_limit": 1})
            assert r.status_code == 200, r.text
            ids = [s["parcel_id"] for rt in r.json()["routes"] for s in rt["stops"]]
            assert sorted(ids) == sorted(p["id"] for p in sc["parcels"])   # each parcel exactly once


def test_bad_input_rejected():
    with TestClient(app) as client:
        r = client.post("/schedule", json={"parcels": [], "couriers": []})
        assert r.status_code == 422
