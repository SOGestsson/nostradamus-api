import numpy as np
import pandas as pd
import pytest

from inventory_algorithm.classical_forecasts import ClassicalForecasts


def _hist(y: np.ndarray) -> pd.DataFrame:
    days = pd.date_range("2020-01-01", periods=len(y), freq="MS")
    return pd.DataFrame({"day": days, "actual_sale": np.maximum(y, 0.0)})


def _path(local_model: str, y: np.ndarray) -> np.ndarray:
    forecaster = ClassicalForecasts(mode="local", local_model=local_model, season_length=12, freq="M")
    path, _ = forecaster.daily_path(_hist(y), 12)
    return path


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1)


def test_ets_seasonal_keeps_monthly_pattern(rng: np.random.Generator) -> None:
    y = 500 + 150 * np.sin(np.arange(60) * 2 * np.pi / 12) + rng.normal(0, 80, 60)
    path = _path("ets_seasonal", y)
    assert path.std() / path.mean() > 0.1


def test_ets_trend_keeps_slope(rng: np.random.Generator) -> None:
    y = 200 + np.arange(60) * 3 + rng.normal(0, 40, 60)
    path = _path("ets_trend", y)
    assert path[-1] - path[0] > 10


def test_ets_flat_is_constant(rng: np.random.Generator) -> None:
    y = 200 + np.arange(60) * 3 + 150 * np.sin(np.arange(60) * 2 * np.pi / 12) + rng.normal(0, 40, 60)
    path = _path("ets_flat", y)
    assert np.allclose(path, path[0])
