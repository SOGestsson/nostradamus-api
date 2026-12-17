"""One item through POST /forecast/generate. A NaN in the JSON body is a 500."""
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


def _months(item_id, count, qty=10.0):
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


def _post(history, **extra):
    payload = {
        "sim_input_his": history,
        "forecast_periods": 12,
        "mode": "local",
        "local_model": "auto_model",
        "season_length": 12,
        "freq": "M",
        "history_end": "2026-10-31",
        **extra,
    }
    response = client.post("/api/v1/forecast/generate", json=payload)
    assert response.status_code == 200, response.text
    assert "NaN" not in response.text
    assert "Infinity" not in response.text
    body = response.json()
    assert len(body["forecasts"]) == 1
    forecast = body["forecasts"][0]
    assert forecast["model_used"]
    assert len(forecast["forecast"]) == 12
    assert all(value is None or isinstance(value, (int, float)) for value in forecast["forecast"])
    return forecast


def test_one_item_without_easter_items():
    forecast = _post(_months("10021", 36, 20.0))
    assert forecast["item_id"] == "10021"
    assert forecast["group"] in ("season", "trend", "neither", None)


def test_one_short_item_has_no_nan():
    forecast = _post(_months("191939", 2, 85.0))
    assert forecast["item_id"] == "191939"
    assert forecast["group"] in ("season", "trend", "neither", None)


def test_one_easter_item():
    forecast = _post(_months("11803", 30, 5.0), easter_item_ids=["11803"])
    assert forecast["item_id"] == "11803"
    assert all(value is None or value >= 0 for value in forecast["forecast"])
