"""Run: python -m pytest test_selection.py"""
import numpy as np
import pandas as pd
import pytest

from classical_forecasts import (
    _MODELS_BY_GROUP, ClassicalForecasts, _choose_model, _history_group, _seasonal_average,
)

END = '2026-10-01'


def hist(y, uid='a'):
    days = pd.date_range(end=END, periods=len(y), freq='MS')
    return pd.DataFrame({'item_id': uid, 'day': days, 'actual_sale': np.asarray(y, float)})


def forecast(y, **kw):
    return ClassicalForecasts(freq='M').auto_model_forecast_panel(
        hist(y), 12, metric='wape_bias', n_windows=1, history_end=END, **kw)


YEAR = np.array([20, 30, 60, 100, 140, 170, 180, 170, 140, 100, 60, 30.0])


def test_same_season_both_years_is_kept_in_full():
    o = forecast(np.tile(YEAR, 3)[:35])
    assert set(o['model_used']) == {'SeasonalAverage'}
    np.testing.assert_allclose(o['yhat'], np.tile(YEAR, 4)[35:47], rtol=1e-6)


def test_level_is_the_last_12_months():
    y = np.r_[YEAR * 3, YEAR]
    assert _seasonal_average(y)[0].sum() == pytest.approx(YEAR.sum())


def test_one_off_peak_is_not_repeated_as_a_season():
    y = np.full(35, 100.0) + np.random.default_rng(0).normal(0, 5, 35)
    y[27] = 900
    assert forecast(y)['yhat'].max() < 200


def test_summer_item_first_sold_inside_the_history():
    # No sales in the first five months, then summers of the same size.
    y = np.zeros(35)
    for start in (5, 17, 29):
        y[start:start + 3] = (3800, 3000, 4200)
    o = forecast(y[:31])  # ends June 2026 in the pattern
    assert o['yhat'].max() > 3000 and o['yhat'].min() < 100


def test_months_before_the_first_sale_are_not_zeros():
    y = np.r_[np.zeros(15), np.full(20, 50.0)]
    np.testing.assert_allclose(_seasonal_average(y)[0], 50.0)


def test_short_history_keeps_the_earlier_selection():
    y = np.random.default_rng(1).normal(100, 10, 14)
    assert 'SeasonalAverage' not in set(forecast(y)['model_used'])


def test_steady_growth_is_won_by_another_model():
    o = forecast(100 + 4 * np.arange(35) + np.random.default_rng(2).normal(0, 3, 35))
    assert 'SeasonalAverage' not in set(o['model_used'])
    assert o['yhat'].iloc[0] > 220  # last month is about 236, last 12 months 214


def test_small_lead_does_not_change_the_model():
    r = np.random.default_rng(0)
    noise = r.normal(0, 5, 7)
    e = pd.DataFrame({'SeasonalAverage': 30 + noise, 'Theta': 29 - noise})
    assert _choose_model(e) == 'SeasonalAverage'
    e['Theta'] = e['SeasonalAverage'] - 5 + r.normal(0, 1, 7)
    assert _choose_model(e) == 'Theta'


def test_closed_item_stays_zero():
    assert forecast(np.r_[np.full(10, 80.0), np.zeros(25)])['yhat'].sum() == 0


def test_an_item_gets_the_same_forecast_alone_and_with_others():
    r = np.random.default_rng(3)
    items = [np.tile(YEAR, 3)[:35] * r.normal(1, .2, 35), r.normal(100, 30, 35), r.normal(50, 5, 22)]
    f = ClassicalForecasts(freq='M')
    both = f.auto_model_forecast_panel(
        pd.concat([hist(y, str(i)) for i, y in enumerate(items)]), 12, metric='wape_bias', n_windows=1, history_end=END)
    for i, y in enumerate(items):
        np.testing.assert_allclose(both[both['unique_id'] == str(i)]['yhat'], forecast(y)['yhat'], rtol=1e-6)


def test_earlier_selection_is_still_available():
    assert 'SeasonalAverage' not in set(forecast(np.tile(YEAR, 3)[:35], use_seasonal_average=False)['model_used'])


def test_safety_stock_is_tested_with_the_same_model():
    r = np.random.default_rng(4)
    now, monthly = ClassicalForecasts(freq='M').safety_stock(
        hist(np.tile(YEAR, 3)[:35] * r.normal(1, .15, 35)), 60, metric='wape_bias', n_windows=1,
        history_end=END, start_date='2026-11-01')
    assert now['model_used'].iloc[0] == 'SeasonalAverage'
    assert now['safety_stock_source'].iloc[0] == 'test_errors'
    assert monthly['safety_stock'].max() > 1.5 * monthly['safety_stock'].min()


def test_saved_model_name_can_be_reused():
    f = ClassicalForecasts(freq='M')
    o = f.forecast_panel_with_selected_models(hist(np.tile(YEAR, 3)[:35]), 12, {'a': 'SeasonalAverage'})
    assert set(o['model_used']) == {'SeasonalAverage'}
    assert (o['upper_95'] >= o['yhat']).all()


def test_groups():
    r = np.random.default_rng(5)
    assert _history_group(np.tile(YEAR, 3)[:35] * r.normal(1, .1, 35)) == 'season'
    assert _history_group(100 + 4 * np.arange(35) + r.normal(0, 5, 35)) == 'trend'
    assert _history_group(r.normal(100, 20, 35)) == 'neither'
    assert _history_group(np.full(35, 10.0)) == 'neither'


def test_slow_models_are_never_tried():
    tried = {m for models in _MODELS_BY_GROUP.values() for m in models}
    assert not tried & {'AutoARIMA', 'AutoETS'}


def test_report_says_which_model_and_why():
    r = np.random.default_rng(6)
    f = ClassicalForecasts(freq='M')
    h = pd.concat([hist(np.tile(YEAR, 3)[:35] * r.normal(1, .1, 35), 'a'), hist(r.normal(100, 20, 35), 'b')])
    o = f.auto_model_forecast_panel(h, 12, metric='wape_bias', n_windows=1, history_end=END)
    report = f.selection_report.set_index('unique_id')
    assert report.loc['a', 'group'] == 'season' and report.loc['b', 'group'] == 'neither'
    used = o.drop_duplicates('unique_id').set_index('unique_id')['model_used']
    assert (report['model'] == used[report.index]).all()
    assert (report['tests'] == 7).all()
