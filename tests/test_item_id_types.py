"""Item ids may be numbers or text, and both endpoints return them as sent.

Covers POST /forecast/generate_daily and POST /simulation/raw_simulate, the two
calls an external integration (e.g. Business Central item numbers) chains together.
"""
import json

import pandas as pd
import pytest

from api.item_ids import coerce_item_id_column, normalize_item_id

API_KEY = "test-key"


@pytest.fixture
def client(monkeypatch):
    from fastapi.testclient import TestClient
    from main import app

    monkeypatch.setenv("API_KEY", API_KEY)
    monkeypatch.delenv("API_KEYS", raising=False)
    return TestClient(app, headers={"X-Api-Key": API_KEY})


def _history(item_id, level=10.0):
    days = pd.date_range("2022-01-01", periods=24, freq="MS")
    return [
        {"item_id": item_id, "actual_sale": level + (i % 4), "day": d.strftime("%Y-%m-%d")}
        for i, d in enumerate(days)
    ]


def _sim_rows(item_id, daily_forecast=1.0, days=120):
    extra_params = json.dumps({"extra_params": [{
        "current_inventory": 0, "lead_time": 10, "order_freq": 10, "backorder": 0, "service_level": 0.95,
    }]})
    dates = pd.date_range("2023-01-01", periods=days, freq="D")
    return [
        {
            "item_id": item_id,
            "day": d.strftime("%Y-%m-%d"),
            "forecast": daily_forecast,
            "variance": 1.0,
            "actual_sale": None,
            "order_day": 1 if i % 10 == 0 else 0,
            "delivery": 1 if i >= 10 and (i - 10) % 10 == 0 else 0,
            "extra_params": extra_params,
        }
        for i, d in enumerate(dates)
    ]


def _simulate(client, rows):
    resp = client.post("/api/v1/simulation/raw_simulate", json={"inv_df": rows})
    assert resp.status_code == 200, resp.text
    return resp.json()["simulator_output"]


def _purchases(output, item_id):
    return [row["purchase_qty"] for row in output if row["item_id"] == item_id]


@pytest.mark.parametrize("value, expected", [
    (127892, 127892),
    (12.0, 12),
    ("127892", "127892"),
    ("00123", "00123"),
    ("RK-11442", "RK-11442"),
    ("1e5", "1e5"),
])
def test_normalize_item_id_keeps_numbers_and_text_apart(value, expected):
    result = normalize_item_id(value)
    assert result == expected
    assert type(result) is type(expected)


def test_coerce_item_id_column_numeric_stays_int64():
    assert coerce_item_id_column(pd.Series([1, 2, 3])).dtype == "int64"
    # A missing id is grouped under 0, as before.
    assert coerce_item_id_column(pd.Series([5, None])).tolist() == [5, 0]


def test_coerce_item_id_column_text_is_untouched():
    assert coerce_item_id_column(pd.Series(["00123", "AB-1", 7])).tolist() == ["00123", "AB-1", 7]


@pytest.mark.parametrize("item_id", [127892, "127892", "00123", "RK-11442"])
@pytest.mark.parametrize("local_model", ["naive", "auto_model"])
def test_generate_daily_returns_item_id_as_sent(client, item_id, local_model):
    resp = client.post("/api/v1/forecast/generate_daily", json={
        "sim_input_his": _history(item_id),
        "forecast_periods": 1,
        "mode": "local",
        "local_model": local_model,
        "season_length": 12,
        "freq": "M",
    })
    assert resp.status_code == 200, resp.text
    forecast = resp.json()["forecasts"][0]
    assert forecast["item_id"] == item_id
    assert type(forecast["item_id"]) is type(item_id)
    assert not forecast.get("error")


@pytest.mark.parametrize("item_id", [127892, "127892", "00123", "RK-11442"])
def test_raw_simulate_returns_item_id_as_sent(client, item_id):
    output = _simulate(client, _sim_rows(item_id))
    assert len(output) == 120
    assert all(row["item_id"] == item_id and type(row["item_id"]) is type(item_id) for row in output)


def test_raw_simulate_text_id_gives_same_plan_as_numeric_id(client):
    numeric = _purchases(_simulate(client, _sim_rows(1)), 1)
    text = _purchases(_simulate(client, _sim_rows("AB-1")), "AB-1")
    assert sum(numeric) > 0
    assert text == numeric


def test_raw_simulate_keeps_text_items_separate(client):
    """Two text ids used to collapse into item 0 and be simulated as one item."""
    alone_1 = _purchases(_simulate(client, _sim_rows("AB-1", daily_forecast=1.0)), "AB-1")
    alone_2 = _purchases(_simulate(client, _sim_rows("AB-2", daily_forecast=2.0)), "AB-2")

    together = _simulate(client, _sim_rows("AB-1", daily_forecast=1.0) + _sim_rows("AB-2", daily_forecast=2.0))

    assert {row["item_id"] for row in together} == {"AB-1", "AB-2"}
    assert _purchases(together, "AB-1") == alone_1
    assert _purchases(together, "AB-2") == alone_2
    assert alone_1 != alone_2


def test_raw_simulate_number_and_text_ids_in_one_request(client):
    output = _simulate(client, _sim_rows(100) + _sim_rows("A100", daily_forecast=2.0))
    assert [row["item_id"] for row in output[:120]] == [100] * 120
    assert [row["item_id"] for row in output[120:]] == ["A100"] * 120


def test_raw_simulate_uses_safety_stock_for_the_order_day(client):
    rows = _sim_rows(1, daily_forecast=1.0, days=80)
    for index, row in enumerate(rows):
        extra = json.loads(row["extra_params"])
        extra["extra_params"][0]["safety_stock"] = 40 if index < 40 else 5
        row["extra_params"] = json.dumps(extra)
    purchases = _purchases(_simulate(client, rows), 1)
    assert purchases[0] > purchases[40]
