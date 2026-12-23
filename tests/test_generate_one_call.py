"""Forecast with and without safety stock on POST /forecast/generate."""
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)

PLAIN_KEYS = {"forecasts", "total_items", "mode", "model", "periods", "frequency"}


def _months(item_id, count=36, qty=20.0):
    rows = []
    year, month = 2024, 1
    for _ in range(count):
        rows.append({
            "item_id": item_id,
            "actual_sale": qty,
            "day": f"{year:04d}-{month:02d}-01",
        })
        month += 1
        if month == 13:
            month = 1
            year += 1
    return rows


def _payload(**extra):
    body = {
        "sim_input_his": _months("10021"),
        "forecast_periods": 12,
        "mode": "local",
        "local_model": "auto_model",
        "season_length": 12,
        "freq": "M",
        "history_end": "2026-10-31",
    }
    body.update(extra)
    return body


def test_generate_without_days_is_forecast_only():
    response = client.post("/api/v1/forecast/generate", json=_payload())
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == PLAIN_KEYS
    assert "now" not in body
    assert "monthly" not in body
    assert "safety_stock_error" not in body
    assert len(body["forecasts"][0]["forecast"]) == 12


def test_generate_async_without_days_is_forecast_only():
    response = client.post("/api/v1/forecast/generate_async", json=_payload())
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == PLAIN_KEYS


def test_generate_with_days_returns_safety_stock():
    plain = client.post("/api/v1/forecast/generate", json=_payload()).json()
    response = client.post("/api/v1/forecast/generate", json=_payload(
        days={"10021": 37},
        service_level={"10021": 0.95},
        start_date="2026-12-22",
        final_forecast=[{"item_id": "10021", "ds": "2026-11-01", "qty": 20}],
    ))
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["forecasts"][0]["forecast"] == plain["forecasts"][0]["forecast"]
    assert body["now"]
    assert body["monthly"]
    assert body["now"][0]["unique_id"] == "10021"
    assert body["now"][0]["safety_stock"] is None or body["now"][0]["safety_stock"] >= 0
    stock = client.post("/api/v1/forecast/safety_stock", json={
        "sim_input_his": _months("10021"),
        "days": {"10021": 37},
        "service_level": {"10021": 0.95},
        "start_date": "2026-12-22",
        "history_end": "2026-10-31",
        "final_forecast": [{"item_id": "10021", "ds": "2026-11-01", "qty": 20}],
        "forecast_periods": 12,
        "season_length": 12,
        "freq": "M",
        "mode": "local",
        "local_model": "auto_model",
    })
    assert stock.status_code == 200, stock.text
    assert body["now"][0]["safety_stock"] == stock.json()["now"][0]["safety_stock"]


def test_generate_with_bad_days_is_400():
    response = client.post("/api/v1/forecast/generate", json=_payload(days={"10021": -1}))
    assert response.status_code == 400


def test_missing_safety_stock_is_null_not_zero():
    response = client.post("/api/v1/forecast/generate", json=_payload(
        days={},
        start_date="2026-12-22",
    ))
    assert response.status_code == 200, response.text
    now = response.json()["now"][0]
    assert now["safety_stock"] is None
    assert now["safety_stock"] != 0
