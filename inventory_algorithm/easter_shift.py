"""Easter shift for items that are sold in the weeks before Easter.

Easter moves by up to five weeks between years, so the same calendar month is
not comparable. The sales days of every year are moved by as many days as Easter
moved, so all years line up with the coming Easter. The model is chosen, tested
and fitted on the moved history. Nothing is added to the forecast afterwards.

Use :func:`forecast_with_easter_shift` for the forecast and
:func:`align_history_to_next_easter` for the history sent to ``safety_stock``.
Only send items that are marked as Easter items.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
from dateutil.easter import easter

# Days before Easter that belong to the Easter season and are moved with it.
SEASON_DAYS = 100
# Sales to shops stop about this many days before Easter. Only used to place a
# monthly total on days; not used where real sales dates are given.
DAYS_SALES_STOP_BEFORE = 7


def easter_sunday(year: int) -> pd.Timestamp:
    return pd.Timestamp(easter(int(year)))


def _month_start(value: Any) -> pd.Timestamp:
    return pd.Timestamp(value).to_period('M').to_timestamp()


def _monthly_to_daily(monthly: pd.Series, easter_of: Callable[[int], pd.Timestamp]) -> pd.Series:
    """Place each month's quantity on its days.

    Evenly, except in the month where the season ends: the days after the end
    get the rate of the next month, the rest goes on the days before it.
    """
    parts = []
    for i, (month, qty) in enumerate(monthly.items()):
        n = month.days_in_month
        days = pd.date_range(month, periods=n)
        rate = np.full(n, float(qty) / n)
        end = easter_of(month.year) - pd.Timedelta(days=DAYS_SALES_STOP_BEFORE)
        after = np.asarray(days > end)
        if _month_start(end) == month and after.any():
            following = monthly.iloc[i + 1] / monthly.index[i + 1].days_in_month if i + 1 < len(monthly) else 0.0
            rate[after] = min(float(following), float(qty) / n)
            rate[~after] = (float(qty) - rate[after].sum()) / (~after).sum()
        parts.append(pd.Series(rate, index=days))
    return pd.concat(parts)


def _move_seasons(
    daily: pd.Series,
    from_easter: Callable[[int], pd.Timestamp],
    to_easter: Callable[[int], pd.Timestamp],
) -> pd.Series:
    """Give each season day the sales that were as many days before Easter."""
    out = daily.copy()
    years = range(daily.index.min().year, daily.index.max().year + 2)
    before = pd.to_timedelta(np.arange(SEASON_DAYS + 1), unit='D')

    def copy(target: pd.DatetimeIndex, source: pd.DatetimeIndex) -> None:
        ok = target.isin(daily.index) & source.isin(daily.index)
        out.loc[target[ok]] = daily.loc[source[ok]].to_numpy()

    for year in years:
        old, new = from_easter(year), to_easter(year)
        if old == new:
            continue
        copy(new - before, old - before)
        if new < old:
            # Now after Easter: use the days that followed the old Easter.
            step = pd.to_timedelta(np.arange(1, (old - new).days + 1), unit='D')
            copy(new + step, old + step)
    return out


def _to_months(daily: pd.Series) -> pd.Series:
    return daily.groupby(daily.index.to_period('M').to_timestamp()).sum()


def _same_day_every_year(reference: pd.Timestamp) -> Callable[[int], pd.Timestamp]:
    return lambda year: pd.Timestamp(int(year), reference.month, reference.day)


def next_easter(last_month: Any) -> pd.Timestamp:
    """First Easter after the last closed month."""
    start = _month_start(last_month) + pd.DateOffset(months=1)
    return next(e for e in (easter_sunday(y) for y in range(start.year, start.year + 2)) if e >= start)


def align_history_to_next_easter(hist: pd.DataFrame, last_month: Any) -> pd.DataFrame:
    """Move every year's season to the coming Easter. Returns monthly rows.

    hist: item_id, day, actual_sale. Monthly rows (dated the 1st) or real sales
        dates; real dates give a better result.
    last_month: last closed month. Later rows are left out, missing months are 0.
    """
    end = _month_start(last_month)
    target = _same_day_every_year(next_easter(end))
    h = hist[['item_id', 'day', 'actual_sale']].copy()
    h['day'] = pd.to_datetime(h['day']).dt.normalize()
    h = h[h['day'] < end + pd.DateOffset(months=1)]
    monthly_input = bool((h['day'].dt.day == 1).all())
    parts = []
    for item, g in h.groupby('item_id', sort=False):
        sales = g.groupby('day')['actual_sale'].sum().astype(float)
        first = _month_start(sales.index.min())
        if monthly_input:
            months = sales.reindex(pd.date_range(first, end, freq='MS')).fillna(0.0).clip(lower=0.0)
            daily = _monthly_to_daily(months, easter_sunday)
        else:
            daily = sales.reindex(pd.date_range(first, end + pd.offsets.MonthEnd(1))).fillna(0.0)
        moved = _to_months(_move_seasons(daily, easter_sunday, target)).clip(lower=0.0)
        parts.append(pd.DataFrame({'item_id': item, 'day': moved.index, 'actual_sale': moved.to_numpy()}))
    if not parts:
        return h.reset_index(drop=True)
    return pd.concat(parts, ignore_index=True)


def forecast_with_easter_shift(
    forecaster: Any, hist: pd.DataFrame, h: int, last_month: Any, **model_args: Any,
) -> pd.DataFrame:
    """AutoModel forecast for Easter items, chosen and fitted on the moved history.

    Same columns as ``auto_model_forecast_panel``. A forecast of 12 months can
    also hold the start of the season after the coming Easter; that part is
    moved from the coming Easter to its own date.
    """
    end = _month_start(last_month)
    aligned = align_history_to_next_easter(hist, end)
    reference = next_easter(end)
    same_day = _same_day_every_year(reference)

    def actual(year: int) -> pd.Timestamp:
        # Until and including the coming Easter the forecast is already right.
        return easter_sunday(year) if year > reference.year else same_day(year)

    def move(months: pd.DatetimeIndex, values: np.ndarray) -> np.ndarray:
        path = pd.Series(np.asarray(values, dtype=float), index=pd.DatetimeIndex(months))
        moved = _to_months(_move_seasons(_monthly_to_daily(path, same_day), same_day, actual))
        return moved.reindex(path.index).to_numpy()

    # Two extra months, so a season that moves earlier has days to take from.
    # With supply given, the safety stock must follow the moved forecast.
    panel = forecaster.auto_model_forecast_panel(
        aligned, h=int(h) + 2, history_end=end, move_forecast=move, **model_args,
    )
    value_cols = [c for c in ('yhat', 'upper_70', 'upper_90', 'upper_95') if c in panel.columns]
    parts = []
    for _uid, g in panel.groupby('unique_id', sort=False):
        g = g.sort_values('ds').copy()
        for col in value_cols:
            g[col] = move(pd.DatetimeIndex(g['ds']), g[col].to_numpy(dtype=float))
        parts.append(g.head(int(h)))
    return pd.concat(parts, ignore_index=True)
