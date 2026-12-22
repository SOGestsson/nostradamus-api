"""Run: python -m pytest test_safety_stock.py  (next to classical_forecasts.py)"""
import numpy as np
import pandas as pd
import pytest

from classical_forecasts import ClassicalForecasts

END = '2026-11-01'
SUMMER = np.array([20, 30, 60, 100, 140, 170, 180, 170, 140, 100, 60, 30.0])


def hist(y, uid='a', end=END):
    days = pd.date_range(end=end, periods=len(y), freq='MS')
    return pd.DataFrame({'item_id': uid, 'day': days, 'actual_sale': np.asarray(y, float)})


def run(h, lead=60, cov=30, level=0.95, **kw):
    supply = pd.DataFrame({'item_id': h['item_id'].unique(), 'lead_time_days': lead,
                           'coverage_days': cov, 'service_level': level})
    return ClassicalForecasts(freq='M').auto_model_forecast_panel(h, 12, metric='wape_bias', supply=supply, **kw)


def noisy_summer(seed=1, years=5):
    r = np.random.default_rng(seed)
    start = pd.date_range(end=END, periods=12 * years, freq='MS').month - 1
    return SUMMER[start] * r.normal(1, 0.15, 12 * years)


def test_perfect_season_needs_no_safety_stock():
    months = pd.date_range(end=END, periods=60, freq='MS').month - 1
    assert run(hist(SUMMER[months]))['safety_stock'].max() < 1


def test_steady_growth_needs_no_safety_stock():
    assert run(hist(100 + 2 * np.arange(60)))['safety_stock'].max() < 1


def test_follows_the_season_of_the_forecast():
    o = run(hist(noisy_summer()))
    by_month = o.set_index(o['ds'].dt.month)['safety_stock']
    assert by_month[6] > 2 * by_month[12]


def test_same_input_same_answer():
    h = hist(noisy_summer())
    pd.testing.assert_frame_equal(run(h), run(h))


def test_longer_lead_time_coverage_and_service_level_raise_it():
    h = hist(noisy_summer())
    base = run(h)['safety_stock'].iloc[0]
    assert run(h, lead=120)['safety_stock'].iloc[0] > base
    assert run(h, cov=90)['safety_stock'].iloc[0] > base
    assert run(h, level=0.98)['safety_stock'].iloc[0] > base
    assert run(h, level=95)['safety_stock'].iloc[0] == base


def test_safety_stock_request_does_not_change_the_forecast():
    h = hist(noisy_summer())
    plain = ClassicalForecasts(freq='M').auto_model_forecast_panel(h, 12, metric='wape_bias')
    pd.testing.assert_frame_equal(run(h)[plain.columns], plain)


def test_item_without_lead_time_is_empty_not_zero():
    h = pd.concat([hist(noisy_summer(1), 'a'), hist(noisy_summer(2), 'b')])
    supply = pd.DataFrame({'item_id': ['a'], 'lead_time_days': [30]})
    o = ClassicalForecasts(freq='M').auto_model_forecast_panel(h, 12, supply=supply)
    b = o[o['unique_id'] == 'b']
    assert b['safety_stock'].isna().all() and set(b['safety_stock_source']) == {'no_days'}


def test_dead_item_is_zero():
    o = run(hist(np.r_[np.full(24, 50.0), np.zeros(30)]))
    assert (o['safety_stock'] == 0).all() and set(o['safety_stock_source']) == {'inactive'}


@pytest.mark.parametrize('n', [2, 5, 9, 14, 20, 26, 37])
def test_short_histories_give_a_number(n):
    o = run(hist(np.random.default_rng(n).normal(100, 20, n)))
    assert np.isfinite(o['safety_stock']).all() and (o['safety_stock'] >= 0).all()


def test_limits_are_ordered_and_above_the_forecast():
    o = run(hist(noisy_summer()), limits_from_test_errors=True)
    assert (o['yhat'] <= o['upper_70']).all()
    assert (o['upper_70'] <= o['upper_90']).all() and (o['upper_90'] <= o['upper_95']).all()


def test_bug1_seasonal_item_with_48_months_is_not_flat():
    picks = [run(hist(noisy_summer(s, 4)))['yhat'] for s in range(8)]
    assert sum(p.max() > 2 * p.min() for p in picks) >= 7


def test_bug2_fixed_model_fills_missing_months():
    y = np.tile([0, 0, 0, 0, 50, 100, 150, 100, 50, 0, 0, 0.0], 5)
    full = hist(y, end='2025-12-01')
    full = full[full['day'] <= '2025-09-01']
    f = ClassicalForecasts(local_model='seasonal_naive', freq='M')
    sparse = f.daily_path(full[full['actual_sale'] > 0], 12)[0]
    np.testing.assert_allclose(sparse, f.daily_path(full, 12)[0])


def test_bug3_floor_name_is_reused():
    f = ClassicalForecasts(freq='M')
    o = f.forecast_panel_with_selected_models(hist(np.full(40, 100.0)), 3, {'a': 'HistoricAverage:floor'})
    assert o['model_used'].iloc[0].startswith('HistoricAverage')


def test_bug4_all_items_start_in_the_same_month():
    h = pd.concat([hist(np.full(40, 90.0), 'a'), hist(np.full(40, 90.0), 'b', '2026-07-01')])
    o = run(h, history_end='2026-11-15')
    assert set(o.groupby('unique_id')['ds'].min()) == {pd.Timestamp('2026-12-01')}


def need(h, days=90, level=0.95, **kw):
    return ClassicalForecasts(freq='M').safety_stock(h, days, level, metric='wape_bias', **kw)


def test_function_matches_the_panel():
    h = hist(noisy_summer())
    now, monthly = need(h, 90)
    np.testing.assert_allclose(monthly['safety_stock'], run(h)['safety_stock'])
    assert now['safety_stock'].iloc[0] == monthly['safety_stock'].iloc[0]


def test_days_per_item_and_missing_days():
    h = pd.concat([hist(noisy_summer(1), 'a'), hist(noisy_summer(2), 'b')])
    now, _ = need(h, {'a': 45})
    now = now.set_index('unique_id')
    assert now.loc['a', 'safety_stock'] > 0 and np.isnan(now.loc['b', 'safety_stock'])


def test_zero_days_is_zero_and_negative_is_refused():
    h = hist(noisy_summer())
    assert need(h, 0)[0]['safety_stock'].iloc[0] == 0
    with pytest.raises(ValueError):
        need(h, -5)


@pytest.mark.parametrize('days', [1, 7, 14, 45, 200, 400, 800])
def test_more_days_never_error(days):
    assert need(hist(noisy_summer()), days)[0]['safety_stock'].iloc[0] > 0


def test_start_date_inside_a_month():
    h = hist(noisy_summer())
    first = need(h, 60)[1].set_index('ds')['safety_stock']
    mid = need(h, 60, start_date='2026-12-16')[0]['safety_stock'].iloc[0]
    # Heading into the season, so mid-December lies between 1 Dec and 1 Jan.
    assert first.iloc[0] < mid < first.iloc[1]
    with pytest.raises(ValueError):
        need(h, 60, start_date='2026-11-16')


def test_known_model_is_kept_when_the_service_level_changes():
    h = hist(noisy_summer())
    first, _ = need(h, 60, 0.95)
    model = str(first['model_used'].iloc[0])
    again, _ = need(h, 60, 0.98, locked_model={'a': model})
    assert str(again['model_used'].iloc[0]) == model
    assert again['safety_stock'].iloc[0] != first['safety_stock'].iloc[0]


def test_planner_quantity_moves_the_safety_stock():
    h = hist(noisy_summer())
    base, m = need(h, 60)
    more = pd.DataFrame({'item_id': 'a', 'ds': m['ds'], 'qty': m['yhat'] * 2})
    assert need(h, 60, final_forecast=more)[0]['safety_stock'].iloc[0] > 1.3 * base['safety_stock'].iloc[0]


def test_one_off_order_is_flagged():
    y = np.random.default_rng(0).normal(100, 8, 60)
    assert need(hist(y))[0]['safety_stock_check'].iloc[0] == ''
    y[-5] = 900
    assert need(hist(y))[0]['safety_stock_check'].iloc[0] == 'large_error'


def test_level_drop_is_flagged():
    r = np.random.default_rng(0)
    now, _ = need(hist(np.r_[r.normal(300, 30, 50), r.normal(100, 15, 10)]))
    assert now['safety_stock_check'].iloc[0] == 'level_change'


def test_service_level_per_item():
    y = noisy_summer(1)
    h = pd.concat([hist(y, u) for u in 'abc'])
    now, monthly = need(h, 90, {'a': 0.90, 'b': 98})
    now = now.set_index('unique_id')
    assert now.loc['b', 'safety_stock'] > now.loc['a', 'safety_stock'] > 0
    assert now.loc['b', 'service_level'] == 0.98
    # Same item alone gives the same answer.
    alone = need(hist(y, 'a'), 90, 0.90)[0]['safety_stock'].iloc[0]
    np.testing.assert_allclose(now.loc['a', 'safety_stock'], alone)
    # No level set means 95%, and the result says so.
    assert now.loc['c', 'service_level'] == 0.95
    assert now.loc['a', 'safety_stock'] < now.loc['c', 'safety_stock'] < now.loc['b', 'safety_stock']
    assert len(monthly) == 36


@pytest.mark.parametrize('empty', [None, np.nan, {}, {'a': None}])
def test_empty_service_level_is_95(empty):
    h = hist(noisy_summer())
    assert need(h, 90, empty)[0]['safety_stock'].iloc[0] == need(h, 90, 0.95)[0]['safety_stock'].iloc[0]


def test_impossible_service_level_is_refused():
    for bad in (0.3, 100, 1.0):
        with pytest.raises(ValueError):
            need(hist(noisy_summer()), 90, bad)


# Monthly sales of a seasonal item with a big November and one missing month.
NOVEMBER_ITEM = [11, 166, 951, 247, 24, 56, 92, 118, 109, 128, 0, 87, 157,
                 148, 859, 292, 45, 63, 133, 102, 80, 142, 159, 114, 105, 148]


def test_one_missing_month_does_not_flatten_a_seasonal_item():
    _, m = need(hist(NOVEMBER_ITEM, end='2026-10-01'), 37)
    by_month = m.set_index(m['ds'].dt.month)['safety_stock']
    assert by_month[11] > 2 * by_month[1]


def test_ordinary_noise_is_rarely_flagged():
    flags = [need(hist(noisy_summer(s, 3)[1:]), 60, n_windows=1)[0]['safety_stock_check'].iloc[0] for s in range(40)]
    assert sum(f == 'large_error' for f in flags) <= 4


def test_result_shows_the_first_day_of_the_period():
    now, _ = need(hist(noisy_summer()), 60, start_date='2026-12-16')
    assert now['period_start'].iloc[0] == pd.Timestamp('2026-12-16')


def test_easter_item_is_low_off_season_and_high_in_season():
    y = np.zeros(34)  # January 2024 - October 2026, sold in January to April only
    y[[0, 1, 2]], y[[13, 14, 15]], y[[24, 25, 26]] = (19, 197, 144), (5, 175, 52), (19, 102, 112)
    _, m = need(hist(y, end='2026-10-01'), 60, n_windows=1)
    by_month = m.set_index(m['ds'].dt.month)['safety_stock']
    assert by_month[2] > 5 * by_month[6]
