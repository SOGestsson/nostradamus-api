"""Run: python -m pytest test_easter_shift.py"""
import numpy as np
import pandas as pd
import pytest

from classical_forecasts import ClassicalForecasts
from easter_shift import (
    align_history_to_next_easter, easter_sunday, forecast_with_easter_shift, next_easter,
)

LAST = '2026-10-01'


def season(year, total=1000.0):
    """Sold evenly from 70 to 8 days before Easter."""
    days = easter_sunday(year) - pd.to_timedelta(np.arange(8, 71), unit='D')
    return pd.Series(total / len(days), index=days)


def monthly(daily, start='2023-11-01', end=LAST, item='a'):
    m = daily.groupby(daily.index.to_period('M').to_timestamp()).sum()
    m = m.reindex(pd.date_range(start, end, freq='MS')).fillna(0.0)
    return pd.DataFrame({'item_id': item, 'day': m.index, 'actual_sale': m.to_numpy()})


def egg(years=(2024, 2025, 2026)):
    return pd.concat([season(y) for y in years])


def by_month(df, value, year):
    d = df[df.iloc[:, 1].dt.year == year] if value == 'actual_sale' else df[df['ds'].dt.year == year]
    key = 'day' if value == 'actual_sale' else 'ds'
    return d.set_index(d[key].dt.month)[value]


def test_easter_dates():
    assert [str(easter_sunday(y).date()) for y in (2024, 2025, 2026, 2027, 2028)] == [
        '2024-03-31', '2025-04-20', '2026-04-05', '2027-03-28', '2028-04-16']
    assert next_easter(LAST) == pd.Timestamp('2027-03-28')
    assert next_easter('2027-03-01') == pd.Timestamp('2028-04-16')


def test_total_is_kept():
    h = monthly(egg())
    assert align_history_to_next_easter(h, LAST)['actual_sale'].sum() == pytest.approx(h['actual_sale'].sum(), rel=0.02)


def test_real_dates_line_up_every_year():
    d = egg()
    h = pd.DataFrame({'item_id': 'a', 'day': d.index, 'actual_sale': d.to_numpy()})
    a = align_history_to_next_easter(h, LAST)
    want = by_month(monthly(season(2027), end='2027-10-01'), 'actual_sale', 2027)
    for year in (2024, 2025, 2026):
        got = by_month(a, 'actual_sale', year)
        for month in (1, 2, 3, 4):
            assert got.get(month, 0.0) == pytest.approx(want[month], abs=20)


def test_monthly_rows_come_closer_than_same_month():
    h = monthly(egg())
    a = align_history_to_next_easter(h, LAST)
    want = by_month(monthly(season(2027), end='2027-10-01'), 'actual_sale', 2027)
    miss = lambda df: sum(abs(by_month(df, 'actual_sale', 2025).get(m, 0) - want[m]) for m in (1, 2, 3, 4))
    assert miss(a) < 0.5 * miss(h)


def test_steady_item_is_not_changed():
    h = monthly(pd.Series(10.0, index=pd.date_range('2023-11-01', '2026-10-31')))
    a = align_history_to_next_easter(h, LAST)
    np.testing.assert_allclose(a['actual_sale'], h['actual_sale'], rtol=0.02)


def test_forecast_follows_the_coming_easter():
    f = ClassicalForecasts(freq='M')
    o = forecast_with_easter_shift(f, monthly(egg()), 12, LAST, metric='wape_bias', n_windows=1)
    assert len(o) == 12 and o['ds'].min() == pd.Timestamp('2026-11-01')
    got, want = by_month(o, 'yhat', 2027), by_month(monthly(season(2027), end='2027-10-01'), 'actual_sale', 2027)
    assert sum(abs(got.get(m, 0) - want[m]) for m in (1, 2, 3, 4)) < 250  # of 1000
    assert got[4] < 30
    assert (o['upper_95'] >= o['yhat'] - 1e-6).all()


def test_season_after_the_coming_easter_gets_its_own_date(monkeypatch):
    # Forecast March 2026 - February 2027. The coming Easter is 5 April 2026, but
    # January and February 2027 belong to Easter 28 March 2027, eight days earlier.
    import classical_forecasts as c
    monkeypatch.setattr(c, '_monthly_anchor_now', lambda: pd.Timestamp('2026-03-01'))
    o = forecast_with_easter_shift(
        ClassicalForecasts(freq='M'), monthly(egg(), end='2026-02-01'), 12, '2026-02-01', metric='wape_bias', n_windows=1)
    got = by_month(o, 'yhat', 2027)
    want = by_month(monthly(season(2027), end='2027-10-01'), 'actual_sale', 2027)
    unmoved = by_month(monthly(season(2026)), 'actual_sale', 2026)
    miss = lambda m: abs(m[1] - want[1]) + abs(m[2] - want[2])
    assert miss(got) < 0.5 * miss(unmoved)


def test_unfinished_month_is_left_out():
    h = pd.concat([monthly(egg()), pd.DataFrame({'item_id': ['a'], 'day': [pd.Timestamp('2026-12-01')], 'actual_sale': [999.0]})])
    assert align_history_to_next_easter(h, LAST)['day'].max() == pd.Timestamp(LAST)


def test_safety_stock_follows_the_moved_forecast():
    """After the coming Easter, forecast and safety stock use the same dates."""
    end = pd.Timestamp('2026-02-28')
    h = monthly(egg())
    h = h[h['day'] <= end]
    item = str(h['item_id'].iloc[0])
    supply = pd.DataFrame({'unique_id': [item], 'days': [37.0], 'service_level': [0.95]})
    o = forecast_with_easter_shift(ClassicalForecasts(freq='M', season_length=12), h, 12, end, supply=supply, start_date='2026-03-10')
    # 37 days are the whole month and the first days of the next one.
    assert (o['period_forecast'] >= 0.999 * o['yhat']).all()
