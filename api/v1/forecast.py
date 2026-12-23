# api/v1/forecast.py - Updated with detailed parameter descriptions

"""
Forecast endpoints using ClassicalForecasts.
"""
import traceback
import math
import asyncio
import uuid
from datetime import datetime
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset

import httpx
import json
import os
import hmac
import hashlib
import time

from fastapi import APIRouter, HTTPException, Request, Depends, Body
import logging

from api.models import ForecastRequest, ForecastDailyResponse, ForecastDailyItemResponse, SafetyStockRequest
from api.security import require_api_key
from api.daily_forecast_utils import monthly_to_daily
from api.item_ids import normalize_item_id
from inventory_algorithm.classical_forecasts import ClassicalForecasts
from inventory_algorithm.easter_shift import align_history_to_next_easter, forecast_with_easter_shift

router = APIRouter()

# Logging
logger = logging.getLogger("nostradamus")
logging.basicConfig(level=logging.INFO)

# Redis-backed job store
REDIS_URL = os.getenv('REDIS_URL', 'redis://localhost:6379/0')
try:
    import redis.asyncio as aioredis
    redis_client = aioredis.from_url(REDIS_URL, decode_responses=True)
except Exception:
    redis_client = None

# Fallback in-memory store if redis isn't available (useful for local/dev)
JOBS: Dict[str, Dict[str, Any]] = {}


async def send_webhook_with_retries(job_id: str, webhook: str, payload: Dict[str, Any], max_attempts: int = 5):
    delays = [1, 5, 30, 120, 600]
    attempt = 0
    last_exc = None
    webhook_secret = os.getenv('WEBHOOK_SECRET')
    secret_bytes = webhook_secret.encode() if webhook_secret else None
    while attempt < max_attempts:
        attempt += 1
        try:
            payload_bytes = json.dumps(payload, separators=(',', ':'), sort_keys=True).encode()
            headers = {}
            if secret_bytes:
                ts = str(int(time.time()))
                signed = hmac.new(secret_bytes, ts.encode() + b'.' + payload_bytes, hashlib.sha256).hexdigest()
                headers['X-Signature'] = f"sha256={signed}"
                headers['X-Signature-Timestamp'] = ts

            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.post(webhook, content=payload_bytes, headers=headers)

            if 200 <= resp.status_code < 300:
                logger.info("webhook sent", extra={'job_id': job_id, 'attempt': attempt, 'status_code': resp.status_code})
                if redis_client:
                    try:
                        await redis_client.hset(_job_key(job_id), mapping={'webhook_attempts': attempt})
                        await redis_client.incr('metrics:webhook:success')
                    except Exception:
                        # Redis is best-effort for metrics; don't fail webhook delivery.
                        pass
                else:
                    if job_id in JOBS:
                        JOBS[job_id]['webhook_attempts'] = attempt
                return True
            else:
                last_exc = f"status={resp.status_code}, body={resp.text}"
        except Exception as e:
            last_exc = str(e)
            logger.warning("webhook attempt failed", extra={'job_id': job_id, 'attempt': attempt, 'error': last_exc})

        if redis_client:
            try:
                await redis_client.hset(_job_key(job_id), mapping={'webhook_attempts': attempt, 'webhook_last_error': last_exc or ''})
                await redis_client.incr('metrics:webhook:attempts')
            except Exception:
                pass
        else:
            if job_id in JOBS:
                JOBS[job_id]['webhook_attempts'] = attempt
                JOBS[job_id]['webhook_last_error'] = last_exc or ''

        await asyncio.sleep(delays[min(attempt-1, len(delays)-1)])

    dlq_entry = {
        'job_id': job_id,
        'webhook': webhook,
        'payload': payload,
        'attempts': attempt,
        'last_error': last_exc
    }
    try:
        if redis_client:
            try:
                await redis_client.rpush('webhook:dlq', json.dumps(dlq_entry))
                await redis_client.incr('metrics:webhook:dlq')
            except Exception as e:
                logger.exception("Failed to push to DLQ", exc_info=e)
        else:
            logger.error("DLQ push (no redis)", extra={'dlq_entry': dlq_entry})
    except Exception as e:
        logger.exception("Failed to push to DLQ", exc_info=e)

    if redis_client:
        try:
            await redis_client.incr('metrics:webhook:failed')
        except Exception:
            pass
    return False


def _job_key(job_id: str) -> str:
    return f"job:{job_id}"


def _normalize_and_aggregate_history(df_his: pd.DataFrame, freq: str) -> tuple[pd.DataFrame, str]:
    """Normalize requested frequency and aggregate daily rows when requesting coarser freq.

    This prevents frequency mismatches (e.g., daily timestamps + freq='M') that can
    cause many StatsForecast models to fail and auto_model to collapse to the
    default Naive.
    """
    freq_req = (freq or 'D').strip().upper()

    # Monthly: every period is the first day of the month (YYYY-MM-01). 'ME' is a legacy
    # alias and is normalized the same way as 'M' / 'MS'.
    if freq_req in ('M', 'MS', 'ME'):
        out = df_his.copy()
        p = out['day'].dt.to_period('M')
        out['day'] = p.dt.to_timestamp(how='start')
        out = out.groupby(['item_id', 'day'], as_index=False, sort=True)['actual_sale'].sum()
        return out, 'MS'

    # Weekly: aggregate to weekly sums. Default 'W' is week ending Sunday.
    if freq_req in ('W', 'W-SUN', 'W-MON', 'W-TUE', 'W-WED', 'W-THU', 'W-FRI', 'W-SAT'):
        out = df_his.copy()
        out['day'] = out['day'].dt.to_period('W').dt.to_timestamp('W')
        out = out.groupby(['item_id', 'day'], as_index=False, sort=True)['actual_sale'].sum()
        return out, 'W'

    return df_his, freq_req


def _is_monthly_freq(freq: str) -> bool:
    f = str(freq or "").strip().upper()
    return f.startswith("M")


def _easter_item_ids(request: ForecastRequest, freq_req: str) -> list[str]:
    """Easter ids only for the monthly local path. Anything else leaves items alone."""

    if request.mode != "local" or not _is_monthly_freq(freq_req):
        return []
    return [str(i).strip() for i in (request.easter_item_ids or []) if str(i).strip()]


def _auto_model_options(request: ForecastRequest) -> dict:
    """The same knobs the forecast and the safety-stock call already share."""

    metric = request.auto_model_metric or 'wape_bias'
    cv_h_eff = int(request.auto_model_cv_h) if request.auto_model_cv_h is not None else int(min(request.forecast_periods, max(1, int(request.season_length))))
    cv_h_eff = max(1, cv_h_eff)
    if request.auto_model_n_windows is None:
        n_windows = int(max(1, math.ceil(max(1, int(request.season_length)) / float(cv_h_eff))))
        n_windows = min(n_windows, 24)
    else:
        n_windows = int(max(1, request.auto_model_n_windows))
    return {
        'metric': metric,
        'cv_h': request.auto_model_cv_h,
        'n_windows': n_windows,
        'lookback_days': request.auto_model_lookback_days,
        'lookback_periods': request.auto_model_lookback_periods,
    }


def _align_easter_history(df_his: pd.DataFrame, easter_ids, history_end) -> pd.DataFrame:
    """Line ticked items up on the coming Easter. Everyone else stays as sent."""

    ids = {str(item).strip() for item in (easter_ids or []) if str(item).strip()}
    if df_his.empty or not ids or not history_end:
        return df_his
    key = df_his['item_id'].map(lambda value: str(value).strip())
    mask = key.isin(ids)
    if not bool(mask.any()):
        return df_his
    aligned = align_history_to_next_easter(
        df_his.loc[mask, ['item_id', 'day', 'actual_sale']], history_end,
    )
    return pd.concat([df_his.loc[~mask], aligned], ignore_index=True)


def _results_from_panel(panel: pd.DataFrame, id_map: dict, groups: dict) -> list:
    results = []
    if panel is None or panel.empty:
        return results
    for uid, grp in panel.groupby('unique_id', sort=False):
        try:
            original = id_map.get(str(uid), uid)
            item_id_out = int(original) if isinstance(original, (int, float)) and not isinstance(original, bool) else str(original)
            grp = grp.sort_values('ds')
            model_used = str(grp['model_used'].iloc[0])
            item_result = {
                'item_id': item_id_out,
                'forecast': grp['yhat'].to_numpy(dtype=float).tolist(),
                'forecast_dates': [pd.to_datetime(d).strftime('%Y-%m-%d') for d in grp['ds'].tolist()],
                'model_used': model_used,
                'group': groups.get(str(uid)) or None,
                'periods_forecasted': int(len(grp)),
            }
            for key in ('upper_70', 'upper_90', 'upper_95'):
                if key in grp.columns:
                    item_result[key] = grp[key].to_numpy(dtype=float).tolist()
            results.append(item_result)
            group = item_result['group'] or ''
            print(f"  ✓ Item {uid}: auto_model -> {group} {model_used}".rstrip())
        except Exception as exc:
            print(f"  ✗ Item {uid}: {exc}")
            results.append({
                'item_id': str(uid),
                'error': str(exc),
                'forecast': [],
                'forecast_dates': [],
            })
    return results


def _auto_model_results(
    forecaster: ClassicalForecasts,
    df_his: pd.DataFrame,
    request: ForecastRequest,
    freq_req: str,
    supply=None,
    start_date=None,
    final_forecast=None,
) -> tuple[list, pd.DataFrame]:
    """Normal items on the history as sent. Ticked Easter items on the moved history.

    supply is omitted on a plain forecast. With supply, the same engine run also
    writes the safety stock columns. Do not call safety_stock() afterwards.
    """

    options = _auto_model_options(request)
    extra = {}
    if supply is not None:
        extra = {
            'supply': supply,
            'start_date': start_date,
            'final_forecast': final_forecast,
        }
    easter_ids = set(_easter_item_ids(request, freq_req))
    key = df_his['item_id'].map(lambda value: str(value).strip())
    easter_mask = key.isin(easter_ids)
    id_map = {str(value): value for value in df_his['item_id'].unique()}
    panels = []
    reports = []
    if bool((~easter_mask).any()):
        panel = forecaster.auto_model_forecast_panel(
            df_his.loc[~easter_mask],
            h=request.forecast_periods,
            history_end=request.history_end,
            **options,
            **extra,
        )
        panels.append(panel)
        if forecaster.selection_report is not None:
            reports.append(forecaster.selection_report.copy())
    if bool(easter_mask.any()):
        if not request.history_end:
            raise ValueError('history_end is required for Easter items')
        panel = forecast_with_easter_shift(
            forecaster,
            df_his.loc[easter_mask],
            request.forecast_periods,
            request.history_end,
            **options,
            **extra,
        )
        panels.append(panel)
        if forecaster.selection_report is not None:
            reports.append(forecaster.selection_report.copy())
    forecaster.selection_report = pd.concat(reports, ignore_index=True) if reports else None
    groups = {}
    if forecaster.selection_report is not None:
        groups = {
            str(row.unique_id): str(row.group)
            for row in forecaster.selection_report.itertuples(index=False)
        }
    panel = pd.concat(panels, ignore_index=True) if panels else pd.DataFrame()
    return _results_from_panel(panel, id_map, groups), panel


def _per_item_values(ids: list[str], value) -> list:
    if isinstance(value, dict):
        lookup = {str(key): item for key, item in value.items()}
        return [lookup.get(uid) for uid in ids]
    return [value] * len(ids)


def _supply_from_generate(request: ForecastRequest, df_his: pd.DataFrame) -> pd.DataFrame:
    """Days and service level for the generate call. Same checks as /safety_stock."""

    from inventory_algorithm.classical_forecasts import _normalize_supply

    ids = [str(value) for value in df_his['item_id'].unique()]
    supply = pd.DataFrame({
        'unique_id': ids,
        'days': _per_item_values(ids, request.days),
        'service_level': _per_item_values(ids, request.service_level),
    })
    _normalize_supply(supply)
    return supply


def _safety_tables(panel: pd.DataFrame, supply: pd.DataFrame, start_date) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Same now/monthly tables as ClassicalForecasts.safety_stock, from this panel."""

    from inventory_algorithm.classical_forecasts import _normalize_supply

    if panel is None or panel.empty or 'safety_stock_now' not in panel.columns:
        raise ValueError('safety stock columns are missing from the forecast panel')
    work = panel.copy()
    work['unique_id'] = work['unique_id'].astype(str)
    merged = work.merge(_normalize_supply(supply).reset_index(), on='unique_id', how='left')
    info = ['days', 'service_level', 'safety_stock_source', 'safety_stock_check', 'model_used']
    now = merged.drop_duplicates('unique_id')[['unique_id', 'safety_stock_now', *info]]
    now = now.rename(columns={'safety_stock_now': 'safety_stock'}).reset_index(drop=True)
    first_day = merged.groupby('unique_id')['ds'].min().reindex(now['unique_id']).to_numpy()
    now.insert(1, 'period_start', first_day if start_date is None else pd.Timestamp(start_date).normalize())
    monthly = merged[['unique_id', 'ds', 'yhat', 'safety_stock', 'period_forecast', *info]].copy()
    monthly.insert(2, 'period_start', monthly['ds'])
    last = np.ceil(pd.to_numeric(monthly['days'])).clip(lower=1) - 1
    monthly.insert(3, 'period_end', monthly['ds'] + pd.to_timedelta(last, unit='D'))
    return now, monthly


def _reject_timegpt(request: ForecastRequest) -> None:
    """TimeGPT called Nixtla. Forecasts here are local, or LightGBM on its own routes."""
    if str(getattr(request, "mode", "") or "").strip().lower() == "timegpt":
        raise HTTPException(status_code=400, detail="TimeGPT is not used. Forecasts run locally, or with LightGBM.")


@router.post("/generate")
def generate_forecast(request: ForecastRequest):
    """
    Generate forecasts for items using classical forecasting models or TimeGPT.
    
    ## Forecasting Modes
    - **local**: StatsForecast models (AutoARIMA, ETS, Croston, etc.) - No API key needed
    - **timegpt**: Nixtla TimeGPT cloud API - Requires API key
    
    ## Parameters
    
    **sim_input_his** (required): Historical sales data for forecasting
    - Format: List of dicts with `item_id`, `actual_sale`, `day` (YYYY-MM-DD)
    - Minimum: 5-30 data points depending on model complexity
    - Example: [{"item_id": 100, "actual_sale": 120, "day": "2023-01-01"}]
    
    **forecast_periods** (default: 30): Number of future periods to forecast
    - Range: 1-365 for daily, 1-24 for monthly
    - Example: 7 = forecast next 7 days/months
    
    **mode** (default: 'local'): Forecasting engine
    - 'local': Local StatsForecast models
    - 'timegpt': TimeGPT cloud API
    
    **local_model** (default: 'auto_arima'): Statistical model (only for mode='local')
    - 'auto_arima': Automated ARIMA - best for trend data (20+ points)
    - 'auto_ets': Exponential Smoothing - best for seasonal data (30+ points)
    - 'naive': Simple forecast (last value) - works with any data
    - 'seasonal_naive': Repeats seasonal pattern - needs 1 full season
    - 'croston_optimized': For intermittent/sparse demand
    - 'adida': Adaptive intermittent demand
    - 'theta': Theta method - balanced approach
    - 'optimized_theta': Optimized theta
    - 'auto_ces': Complex exponential smoothing
    - 'auto_model': Automatically selects the best StatsForecast model per item via cross-validation (defaults to a robust RMSE+MAE rank aggregation; excludes TimeGPT/LightGPT)

    **auto_model_metric** (optional): Scoring metric for local_model='auto_model'
    - 'wape_bias' (default): WAPE primary with symmetric |bias| penalty (best for inventory)
    - 'wape': choose lowest WAPE
    - 'robust': rank-aggregate RMSE and MAE
    - 'rmse': choose lowest RMSE
    - 'mae': choose lowest MAE

    **auto_model_cv_h** (optional): Cross-validation horizon per window (in periods)
    - If omitted: uses min(forecast_periods, season_length)

    **auto_model_n_windows** (optional): Number of rolling CV windows
    - If omitted: 1

    **auto_model_lookback_days** (optional): Use only the last N days of history per item for selection + final fit
    - Example: 730 for ~2 years of daily data

    **auto_model_lookback_periods** (optional): Use only the last N observations per item
    - Example: 24 for last 24 months (monthly series)

    **history_end** (optional): Last closed month, YYYY-MM-01. Forecasts start the month after.

    **easter_item_ids** (optional): Item ids the user has ticked as Easter items
    - Monthly local forecasts only. Their history is moved onto the coming Easter
      before the model is chosen. Nothing is added afterwards. Unmarked items are unchanged.
    - Omitted or empty: current AutoModel behaviour, unchanged.
    - Aliases: paskavara_item_ids, easterItemIds

    **days**, **service_level**, **start_date**, **final_forecast** (optional):
    Same meaning as POST /safety_stock. Omit days: the answer is a forecast only,
    with no safety stock fields. With days, the engine runs once and the answer
    also has now and monthly. Missing safety stock is null, never 0.
    If only safety stock fails, the forecast is still returned with safety_stock_error.
    
    **season_length** (default: 12): Length of one seasonal cycle
    - 7 = weekly seasonality (for daily data)
    - 12 = yearly seasonality (for monthly data)
    - 24 = daily seasonality (for hourly data)
    - 52 = yearly seasonality (for weekly data)
    
    **freq** (default: 'D'): Frequency/interval of time series data
    - 'D': Daily
    - 'M' / 'MS' / 'ME': Monthly; all use the first day of each month (YYYY-MM-01). 'ME' is a legacy alias.
    - 'W': Weekly
    - 'H': Hourly
    - 'Q': Quarterly
    - 'Y': Yearly
    - Must match your input data frequency
    
    **api_key** (optional): Nixtla API key for TimeGPT mode
    - Required when mode='timegpt'
    - Alternative: Set NIXTLA_API_KEY environment variable
    
    **quantiles** (optional): Quantile levels for uncertainty intervals (TimeGPT only)
    - Format: List of floats between 0 and 1
    - Example: [0.1, 0.5, 0.9] for 10th, 50th, 90th percentiles
    - Use for safety stock calculations and confidence intervals
    
    ## Quick Guide by Use Case
    - **Daily demand, next week**: freq='D', season_length=7, forecast_periods=7
    - **Monthly sales, next 6 months**: freq='M', season_length=12, forecast_periods=6
    - **Sparse/intermittent demand**: local_model='croston_optimized'
    - **Need uncertainty estimates**: mode='timegpt', quantiles=[0.1, 0.5, 0.9]
    
    ## Returns
    Dictionary containing:
    - forecasts: List of forecast results per item
    - total_items: Number of items processed
    - mode: Forecasting mode used
    - model: Model used
    - periods: Number of periods forecasted
    - frequency: Data frequency
    
    ## Example Request
    ```json
    {
      "sim_input_his": [
        {"item_id": 100, "actual_sale": 120, "day": "2023-01-01"},
        {"item_id": 100, "actual_sale": 115, "day": "2023-02-01"}
      ],
      "forecast_periods": 6,
      "mode": "local",
      "local_model": "auto_ets",
      "season_length": 12,
            "freq": "M"
    }
    ```
    """
    try:
        print(f"Starting forecast generation with mode: {request.mode}")
        _reject_timegpt(request)

        # Safety: auto_model is StatsForecast-only; disallow accidental TimeGPT mode.
        if request.local_model in ('auto_model', 'automodel') and request.mode != 'local':
            raise HTTPException(status_code=400, detail="local_model='auto_model' requires mode='local' (StatsForecast only)")
        
        # Convert input data to DataFrame
        df_his = pd.DataFrame(request.sim_input_his)
        
        # Validate required columns
        required_cols = ['item_id', 'actual_sale', 'day']
        missing_cols = [col for col in required_cols if col not in df_his.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Convert date column to datetime
        df_his['day'] = pd.to_datetime(df_his['day'])

        df_his, freq_req = _normalize_and_aggregate_history(df_his, request.freq)

        # Initialize forecaster
        forecaster = ClassicalForecasts(
            mode=request.mode,
            api_key=request.api_key,
            quantiles=request.quantiles,
            local_model=request.local_model,
            season_length=request.season_length,
            freq=freq_req
        )
        
        print(f"Forecaster initialized: {request.local_model if request.mode == 'local' else 'TimeGPT'}")
        
        results = []
        unique_items = df_his['item_id'].unique()

        print(f"Generating forecasts for {len(unique_items)} items")

        # Auto-select best StatsForecast model per item (explicitly not TimeGPT/LightGPT)
        safety_now = safety_monthly = None
        safety_error = None
        want_safety = request.days is not None
        if want_safety and not (request.mode == 'local' and request.local_model in ('auto_model', 'automodel')):
            raise ValueError('days requires local_model=auto_model')
        if request.mode == 'local' and request.local_model in ('auto_model', 'automodel'):
            supply = None
            final = None
            if want_safety:
                supply = _supply_from_generate(request, df_his)
                final = pd.DataFrame(request.final_forecast) if request.final_forecast else None
            try:
                results, panel = _auto_model_results(
                    forecaster, df_his, request, freq_req,
                    supply=supply, start_date=request.start_date, final_forecast=final,
                )
                if want_safety:
                    try:
                        safety_now, safety_monthly = _safety_tables(panel, supply, request.start_date)
                    except Exception as exc:
                        safety_error = str(exc).strip() or type(exc).__name__
            except Exception as exc:
                if not want_safety:
                    raise
                # Forecast can still be saved. Old safety stock stays in the app.
                safety_error = str(exc).strip() or type(exc).__name__
                results, _panel = _auto_model_results(forecaster, df_his, request, freq_req)
        else:
            for item_id in unique_items:
                try:
                    item_data = df_his[df_his['item_id'] == item_id].sort_values('day').reset_index(drop=True)

                    forecast_values, quantiles = forecaster.daily_path(
                        item_data, periods=request.forecast_periods
                    )

                    last_date = item_data['day'].max()
                    offset = to_offset(freq_req)
                    future_dates = pd.date_range(
                        start=last_date + offset,
                        periods=request.forecast_periods,
                        freq=freq_req
                    )

                    item_result = {
                        'item_id': int(item_id) if isinstance(item_id, (int, float)) else str(item_id),
                        'forecast': forecast_values.tolist(),
                        'forecast_dates': [d.strftime('%Y-%m-%d') for d in future_dates],
                        'model_used': request.local_model if request.mode == 'local' else 'timegpt',
                        'periods_forecasted': len(forecast_values)
                    }
                    if quantiles is not None:
                        if quantiles.get('upper_70') is not None:
                            item_result['upper_70'] = quantiles['upper_70'].tolist()
                        if quantiles.get('upper_90') is not None:
                            item_result['upper_90'] = quantiles['upper_90'].tolist()
                        if quantiles.get('upper_95') is not None:
                            item_result['upper_95'] = quantiles['upper_95'].tolist()
                    results.append(item_result)

                    print(f"  ✓ Item {item_id}: forecast generated")

                except Exception as e:
                    print(f"  ✗ Item {item_id}: {str(e)}")
                    results.append({
                        'item_id': int(item_id) if isinstance(item_id, (int, float)) else str(item_id),
                        'error': str(e),
                        'forecast': [],
                        'forecast_dates': []
                    })
        
        print(f"Forecast generation completed: {len(results)} items processed")

        body = {
            'forecasts': results,
            'total_items': len(unique_items),
            'mode': request.mode,
            'model': request.local_model if request.mode == 'local' else 'timegpt',
            'periods': request.forecast_periods,
            'frequency': freq_req
        }
        if want_safety:
            if safety_error:
                body['safety_stock_error'] = safety_error
            else:
                body['now'] = _json_records(safety_now)
                body['monthly'] = _json_records(safety_monthly)
        return _json_value(body)

    except ValueError as e:
        if request.days is not None:
            raise HTTPException(status_code=400, detail=str(e)) from e
        raise HTTPException(status_code=500, detail=_failure_detail(e, "Forecast error")) from e
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=_failure_detail(e, "Forecast error")) from e


@router.post("/generate_daily", response_model=ForecastDailyResponse)
def generate_forecast_daily(
    request: ForecastRequest = Body(
        ...,
        examples={
            "monthly_auto_model": {
                "summary": "Monthly AutoModel → daily output",
                "description": "Use monthly input (freq='M') and AutoModel selection.",
                "value": {
                    "sim_input_his": [
                        {"item_id": 100, "actual_sale": 120, "day": "2023-01-01"},
                        {"item_id": 100, "actual_sale": 115, "day": "2023-02-01"},
                    ],
                    "forecast_periods": 6,
                    "mode": "local",
                    "local_model": "auto_model",
                    "season_length": 12,
                    "freq": "M",
                    "auto_model_metric": "wape_bias",
                    "auto_model_n_windows": 2,
                },
            }
        },
    )
):
    """
    Classical forecast at monthly frequency, returned at daily level.

    Uses the same request as POST /generate. Runs the classical (StatsForecast)
    forecast to get monthly point forecasts and quantiles (upper_70, upper_90,
    upper_95), then expands each month to daily:
    - daily forecast = monthly forecast / number of days in month
    - daily variance from quantiles (normal fit, average of sigma from 70/90/95,
      then variance_month / n_days), or fallback (daily_forecast * 0.2)^2 when
      no quantiles. All variance clamped non-negative.

    Returns per item: forecast_dates (daily), forecast (daily), variance (daily).

    Intended for monthly input (freq M/MS/ME, all month-start periods); other frequencies work but expansion
    is one day per period.

    Response is built from ForecastDailyResponse/ForecastDailyItemResponse; when
    adding or changing response fields, update the model and the results dict together.
    """
    try:
        # This endpoint is only intended for monthly input.
        _reject_timegpt(request)
        if (request.freq or "").strip().upper() not in ("M", "MS", "ME"):
            raise HTTPException(status_code=400, detail="generate_daily requires monthly input: freq must be one of 'M', 'MS', 'ME'")

        if request.local_model in ('auto_model', 'automodel') and request.mode != 'local':
            raise HTTPException(status_code=400, detail="local_model='auto_model' requires mode='local' (StatsForecast only)")

        df_his = pd.DataFrame(request.sim_input_his)
        required_cols = ['item_id', 'actual_sale', 'day']
        missing_cols = [col for col in required_cols if col not in df_his.columns]
        if missing_cols:
            raise HTTPException(status_code=400, detail=f"Missing required columns: {missing_cols}")

        df_his['day'] = pd.to_datetime(df_his['day'])
        df_his, freq_req = _normalize_and_aggregate_history(df_his, request.freq)

        forecaster = ClassicalForecasts(
            mode=request.mode,
            api_key=request.api_key,
            quantiles=request.quantiles,
            local_model=request.local_model,
            season_length=request.season_length,
            freq=freq_req,
        )

        results = []
        unique_items = df_his['item_id'].unique()

        if request.mode == 'local' and request.local_model in ('auto_model', 'automodel'):
            metric = request.auto_model_metric or 'wape_bias'
            cv_h_eff = int(request.auto_model_cv_h) if request.auto_model_cv_h is not None else int(min(request.forecast_periods, max(1, int(request.season_length))))
            cv_h_eff = max(1, cv_h_eff)
            n_windows = int(max(1, request.auto_model_n_windows)) if request.auto_model_n_windows is not None else int(max(1, math.ceil(max(1, int(request.season_length)) / float(cv_h_eff))))
            n_windows = min(n_windows, 24)

            panel_fcst = forecaster.auto_model_forecast_panel(
                df_his,
                h=request.forecast_periods,
                metric=metric,
                cv_h=request.auto_model_cv_h,
                n_windows=n_windows,
                lookback_days=request.auto_model_lookback_days,
                lookback_periods=request.auto_model_lookback_periods,
            )
            id_map = {str(v): v for v in unique_items}
            for uid, grp in panel_fcst.groupby('unique_id', sort=False):
                try:
                    item_id_out = normalize_item_id(id_map.get(str(uid), uid))
                    grp = grp.sort_values('ds')
                    model_used = str(grp['model_used'].iloc[0])
                    f_dates = [pd.to_datetime(d).strftime('%Y-%m-%d') for d in grp['ds'].tolist()]
                    f_vals = grp['yhat'].to_numpy(dtype=float).tolist()
                    u70 = grp['upper_70'].to_numpy(dtype=float).tolist() if 'upper_70' in grp.columns else None
                    u90 = grp['upper_90'].to_numpy(dtype=float).tolist() if 'upper_90' in grp.columns else None
                    u95 = grp['upper_95'].to_numpy(dtype=float).tolist() if 'upper_95' in grp.columns else None
                    daily_dates, daily_forecast, daily_variance = monthly_to_daily(f_dates, f_vals, u70, u90, u95)
                    results.append({
                        'item_id': item_id_out,
                        'forecast_dates': daily_dates,
                        'forecast': daily_forecast,
                        'variance': daily_variance,
                        'model_used': model_used,
                        'periods_forecasted': len(daily_dates),
                    })
                except Exception as e:
                    results.append({'item_id': normalize_item_id(id_map.get(str(uid), uid)), 'error': str(e), 'forecast_dates': [], 'forecast': [], 'variance': []})
        else:
            for item_id in unique_items:
                try:
                    item_data = df_his[df_his['item_id'] == item_id].sort_values('day').reset_index(drop=True)
                    forecast_values, quantiles = forecaster.daily_path(item_data, periods=request.forecast_periods)
                    last_date = item_data['day'].max()
                    offset = to_offset(freq_req)
                    future_dates = pd.date_range(start=last_date + offset, periods=request.forecast_periods, freq=freq_req)
                    f_dates = [d.strftime('%Y-%m-%d') for d in future_dates]
                    f_vals = forecast_values.tolist()
                    u70 = quantiles['upper_70'].tolist() if quantiles and quantiles.get('upper_70') is not None else None
                    u90 = quantiles['upper_90'].tolist() if quantiles and quantiles.get('upper_90') is not None else None
                    u95 = quantiles['upper_95'].tolist() if quantiles and quantiles.get('upper_95') is not None else None
                    daily_dates, daily_forecast, daily_variance = monthly_to_daily(f_dates, f_vals, u70, u90, u95)
                    results.append({
                        'item_id': normalize_item_id(item_id),
                        'forecast_dates': daily_dates,
                        'forecast': daily_forecast,
                        'variance': daily_variance,
                        'model_used': request.local_model if request.mode == 'local' else 'timegpt',
                        'periods_forecasted': len(daily_dates),
                    })
                except Exception as e:
                    results.append({
                        'item_id': normalize_item_id(item_id),
                        'error': str(e),
                        'forecast_dates': [],
                        'forecast': [],
                        'variance': [],
                    })

        # Build response from declared model so data and model cannot drift (see ForecastDailyResponse).
        return ForecastDailyResponse(
            forecasts=[ForecastDailyItemResponse(**r) for r in results],
            total_items=len(unique_items),
            mode=request.mode,
            model=request.local_model if request.mode == 'local' else 'timegpt',
            periods=request.forecast_periods,
            frequency=freq_req,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=_failure_detail(e, "Forecast error")) from e


@router.post("/generate_async")
async def generate_forecast_async(request: ForecastRequest):
    """
    Async version of `/generate`. Runs per-item forecasting off the event loop
    using `asyncio.to_thread` so the server remains responsive. Parameters
    and response structure are identical to `/generate`.
    """
    try:
        print(f"Starting async forecast generation with mode: {request.mode}")
        _reject_timegpt(request)
        # With days, use the same one-call path as /generate. Without days, keep today's async path.
        if request.days is not None:
            return await asyncio.to_thread(generate_forecast, request)

        # Safety: auto_model is StatsForecast-only; disallow accidental TimeGPT mode.
        if request.local_model in ('auto_model', 'automodel') and request.mode != 'local':
            raise HTTPException(status_code=400, detail="local_model='auto_model' requires mode='local' (StatsForecast only)")

        df_his = pd.DataFrame(request.sim_input_his)

        required_cols = ['item_id', 'actual_sale', 'day']
        missing_cols = [col for col in required_cols if col not in df_his.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

        df_his['day'] = pd.to_datetime(df_his['day'])

        df_his, freq_req = _normalize_and_aggregate_history(df_his, request.freq)

        forecaster = ClassicalForecasts(
            mode=request.mode,
            api_key=request.api_key,
            quantiles=request.quantiles,
            local_model=request.local_model,
            season_length=request.season_length,
            freq=freq_req
        )

        print(f"Forecaster initialized (async): {request.local_model if request.mode == 'local' else 'TimeGPT'}")

        results = []
        unique_items = df_his['item_id'].unique()

        print(f"Generating async forecasts for {len(unique_items)} items")

        if request.mode == 'local' and request.local_model in ('auto_model', 'automodel'):
            results, _panel = await asyncio.to_thread(_auto_model_results, forecaster, df_his, request, freq_req)
        else:
            for item_id in unique_items:
                try:
                    item_data = df_his[df_his['item_id'] == item_id].sort_values('day').reset_index(drop=True)

                    forecast_values, quantiles = await asyncio.to_thread(
                        forecaster.daily_path, item_data, request.forecast_periods
                    )

                    last_date = item_data['day'].max()
                    offset = to_offset(freq_req)
                    future_dates = pd.date_range(
                        start=last_date + offset,
                        periods=request.forecast_periods,
                        freq=freq_req
                    )

                    item_result = {
                        'item_id': int(item_id) if isinstance(item_id, (int, float)) else str(item_id),
                        'forecast': forecast_values.tolist(),
                        'forecast_dates': [d.strftime('%Y-%m-%d') for d in future_dates],
                        'model_used': request.local_model if request.mode == 'local' else 'timegpt',
                        'periods_forecasted': len(forecast_values)
                    }
                    if quantiles is not None:
                        if quantiles.get('upper_70') is not None:
                            item_result['upper_70'] = quantiles['upper_70'].tolist()
                        if quantiles.get('upper_90') is not None:
                            item_result['upper_90'] = quantiles['upper_90'].tolist()
                        if quantiles.get('upper_95') is not None:
                            item_result['upper_95'] = quantiles['upper_95'].tolist()
                    results.append(item_result)

                    print(f"  ✓ Item {item_id}: async forecast generated")

                except Exception as e:
                    print(f"  ✗ Item {item_id}: {str(e)}")
                    results.append({
                        'item_id': int(item_id) if isinstance(item_id, (int, float)) else str(item_id),
                        'error': str(e),
                        'forecast': [],
                        'forecast_dates': []
                    })

        print(f"Async forecast generation completed: {len(results)} items processed")

        return _json_value({
            'forecasts': results,
            'total_items': len(unique_items),
            'mode': request.mode,
            'model': request.local_model if request.mode == 'local' else 'timegpt',
            'periods': request.forecast_periods,
            'frequency': freq_req
        })

    except Exception as e:
        raise HTTPException(status_code=500, detail=_failure_detail(e, "Forecast error")) from e


@router.post("/generate_job")
async def generate_forecast_job(request: ForecastRequest, req: Request, webhook_url: Optional[str] = None, auth: bool = Depends(require_api_key)):
    """
    Submit an asynchronous forecast job. Returns immediately with a `job_id` and
    a status URL. The job runs in the background and the result can be polled
    via `GET /jobs/{job_id}`. Optionally, provide `webhook_url` as a query
    parameter to receive a POST callback on completion.
    """
    job_id = str(uuid.uuid4())
    now = datetime.utcnow().isoformat()
    job_record = {
        'status': 'pending',
        'result': '',
        'error': '',
        'created_at': now,
        'finished_at': ''
    }

    global redis_client
    if redis_client:
        try:
            # store as hash; result/error stored as JSON string when present
            await redis_client.hset(_job_key(job_id), mapping=job_record)
            # set a default TTL (7 days)
            await redis_client.expire(_job_key(job_id), 60 * 60 * 24 * 7)
        except Exception as e:
            # If Redis is misconfigured/unavailable, fall back to in-memory store.
            logger.warning("Redis unavailable; falling back to in-memory JOBS", extra={'error': str(e)})
            redis_client = None
            JOBS[job_id] = job_record
    else:
        JOBS[job_id] = job_record

    async def _run_job(job_id: str, request_obj: ForecastRequest, webhook: Optional[str]):
        # update status -> running
        global redis_client
        if redis_client:
            try:
                await redis_client.hset(_job_key(job_id), mapping={'status': 'running'})
            except Exception:
                redis_client = None
                if job_id in JOBS:
                    JOBS[job_id]['status'] = 'running'
        else:
            if job_id in JOBS:
                JOBS[job_id]['status'] = 'running'

        # use module-level send_wits pebhook_with_retries defined above

        try:
            # Run the existing synchronous generator in a thread to avoid blocking
            result = await asyncio.to_thread(generate_forecast, request_obj)

            finished_at = datetime.utcnow().isoformat()
            if redis_client:
                try:
                    await redis_client.hset(_job_key(job_id), mapping={
                        'status': 'finished',
                        'result': json.dumps(result),
                        'finished_at': finished_at
                    })
                except Exception:
                    redis_client = None
                    if job_id in JOBS:
                        JOBS[job_id]['status'] = 'finished'
                        JOBS[job_id]['result'] = result
                        JOBS[job_id]['finished_at'] = finished_at
            else:
                if job_id in JOBS:
                    JOBS[job_id]['status'] = 'finished'
                    JOBS[job_id]['result'] = result
                    JOBS[job_id]['finished_at'] = finished_at

            if webhook:
                payload = {'job_id': job_id, 'status': 'finished', 'result': result}
                sent = await send_webhook_with_retries(job_id, webhook, payload)
                if not sent:
                    print(f"Failed to deliver webhook after retries for job {job_id}")

        except Exception as e:
            finished_at = datetime.utcnow().isoformat()
            if redis_client:
                try:
                    await redis_client.hset(_job_key(job_id), mapping={
                        'status': 'failed',
                        'error': str(e),
                        'finished_at': finished_at
                    })
                except Exception:
                    redis_client = None
                    if job_id in JOBS:
                        JOBS[job_id]['status'] = 'failed'
                        JOBS[job_id]['error'] = str(e)
                        JOBS[job_id]['finished_at'] = finished_at
            else:
                if job_id in JOBS:
                    JOBS[job_id]['status'] = 'failed'
                    JOBS[job_id]['error'] = str(e)
                    JOBS[job_id]['finished_at'] = finished_at

            if webhook:
                payload = {'job_id': job_id, 'status': 'failed', 'error': str(e)}
                sent = await send_webhook_with_retries(job_id, webhook, payload)
                if not sent:
                    print(f"Failed to deliver failure webhook after retries for job {job_id}")

    # Schedule background task and return job metadata
    asyncio.create_task(_run_job(job_id, request, webhook_url))

    # NOTE: This router is mounted at /api/v1/forecast
    status_path = f"/api/v1/forecast/jobs/{job_id}"
    base_url = str(req.base_url).rstrip('/')
    if redis_client:
        try:
            status = await redis_client.hget(_job_key(job_id), 'status')
        except Exception:
            redis_client = None
            status = JOBS[job_id]['status']
    else:
        status = JOBS[job_id]['status']
    return {
        'job_id': job_id,
        'status_url': f"{base_url}{status_path}",
        'status': status
    }


@router.get("/jobs/{job_id}")
async def get_job_status(job_id: str, auth: bool = Depends(require_api_key)):
    """Return status and result (if finished) for a submitted job."""
    global redis_client
    if redis_client:
        try:
            data = await redis_client.hgetall(_job_key(job_id))
        except Exception:
            redis_client = None
            data = None
        if data:
            if data.get('result'):
                try:
                    data['result'] = json.loads(data['result'])
                except Exception:
                    pass
            return data

    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@router.get("/webhook/dlq")
async def list_webhook_dlq(limit: int = 100, auth: bool = Depends(require_api_key)):
    """List entries in the webhook dead-letter queue (requires API key if set)."""
    global redis_client
    if not redis_client:
        return {'count': 0, 'dlq': []}
    try:
        items = await redis_client.lrange('webhook:dlq', 0, limit - 1)
    except Exception:
        redis_client = None
        return {'count': 0, 'dlq': []}
    parsed = []
    for it in items:
        try:
            parsed.append(json.loads(it))
        except Exception:
            parsed.append({'raw': it})
    return {'count': len(parsed), 'dlq': parsed}


@router.post("/webhook/dlq/requeue")
async def requeue_webhook_dlq(job_id: str, auth: bool = Depends(require_api_key)):
    """Requeue a DLQ entry by `job_id`. This will remove the DLQ entry and
    attempt delivery again in the background."""
    global redis_client
    if not redis_client:
        raise HTTPException(status_code=500, detail='Redis not configured')

    try:
        items = await redis_client.lrange('webhook:dlq', 0, -1)
    except Exception:
        redis_client = None
        raise HTTPException(status_code=500, detail='Redis not configured')
    found_raw = None
    for raw in items:
        try:
            obj = json.loads(raw)
        except Exception:
            continue
        if obj.get('job_id') == job_id:
            found_raw = raw
            entry = obj
            break

    if not found_raw:
        raise HTTPException(status_code=404, detail='DLQ entry not found')

    # remove single occurrence
    await redis_client.lrem('webhook:dlq', 1, found_raw)

    # re-attempt delivery asynchronously
    webhook = entry.get('webhook')
    payload = entry.get('payload')
    asyncio.create_task(send_webhook_with_retries(job_id, webhook, payload))

    return {'status': 'requeued', 'job_id': job_id}


@router.post("/leadtime_quantile")
def calculate_leadtime_quantile(request: ForecastRequest):
    """
    Calculate lead-time demand quantiles for safety stock calculations.
    
    Uses Monte Carlo simulation to estimate demand variability over lead time,
    accounting for forecast uncertainty. Useful for inventory optimization and
    determining safety stock levels.
    
    ## Parameters
    
    Same as /generate endpoint, with key parameters:
    
    **sim_input_his** (required): Historical sales data
    - Minimum 20-30 data points recommended for accurate quantile estimation
    
    **forecast_periods**: Lead time in periods
    - Example: 7 = 7-day lead time (for daily data)
    - Example: 2 = 2-month lead time (for monthly data)
    
    **mode**: Forecasting engine ('local' or 'timegpt')
    
    **local_model**: Statistical model for local mode
    - Recommended: 'auto_arima' or 'auto_ets' for quantile calculations
    
    ## Returns
    Dictionary containing:
    - leadtime_quantiles: List of quantile results per item
    - Each item includes quantiles at 90%, 95%, and 99% service levels
    - total_items: Number of items processed
    - lead_time_periods: Lead time used
    - mode: Forecasting mode used
    
    ## Service Level Quantiles
    - **q_90**: 90% service level (10% stockout risk)
    - **q_95**: 95% service level (5% stockout risk)
    - **q_99**: 99% service level (1% stockout risk)
    
    ## Use Cases
    - Safety stock calculation
    - Reorder point determination
    - Service level planning
    - Risk assessment
    
    ## Example Request
    ```json
    {
      "sim_input_his": [
        {"item_id": 100, "actual_sale": 120, "day": "2023-01-01"},
        ...more data points...
      ],
      "forecast_periods": 7,
      "mode": "local",
      "local_model": "auto_arima",
      "freq": "D"
    }
    ```
    
    ## Example Response
    ```json
    {
      "leadtime_quantiles": [
        {
          "item_id": 100,
          "lead_time_periods": 7,
          "quantiles": {
            "q_90": 850.5,
            "q_95": 920.3,
            "q_99": 1050.2
          }
        }
      ]
    }
    ```
    """
    try:
        print(f"Starting lead-time quantile calculation")
        _reject_timegpt(request)
        
        # Convert input data to DataFrame
        df_his = pd.DataFrame(request.sim_input_his)
        df_his['day'] = pd.to_datetime(df_his['day'])

        df_his, freq_req = _normalize_and_aggregate_history(df_his, request.freq)
        
        # Initialize forecaster
        forecaster = ClassicalForecasts(
            mode=request.mode,
            api_key=request.api_key,
            quantiles=request.quantiles or [0.5, 0.9, 0.95, 0.99],
            local_model=request.local_model,
            season_length=request.season_length,
            freq=freq_req
        )
        
        print(f"Calculating quantiles for lead-time: {request.forecast_periods} periods")
        
        # Calculate quantiles for each item
        results = []
        unique_items = df_his['item_id'].unique()
        
        for item_id in unique_items:
            try:
                item_data = df_his[df_his['item_id'] == item_id].sort_values('day').reset_index(drop=True)
                
                # Calculate quantiles for different service levels
                quantiles = {}
                for service_level in [0.90, 0.95, 0.99]:
                    q_value = forecaster.leadtime_total_quantile(
                        item_data,
                        L=request.forecast_periods,
                        serv_lev=service_level,
                        trials=2000
                    )
                    quantiles[f'q_{int(service_level*100)}'] = round(q_value, 2)
                
                results.append({
                    'item_id': int(item_id) if isinstance(item_id, (int, float)) else str(item_id),
                    'lead_time_periods': request.forecast_periods,
                    'quantiles': quantiles
                })
                
                print(f"  ✓ Item {item_id}: quantiles calculated")
                
            except Exception as e:
                print(f"  ✗ Item {item_id}: {str(e)}")
                results.append({
                    'item_id': int(item_id) if isinstance(item_id, (int, float)) else str(item_id),
                    'error': str(e)
                })
        
        print(f"Quantile calculation completed: {len(results)} items processed")
        
        return {
            'leadtime_quantiles': results,
            'total_items': len(unique_items),
            'lead_time_periods': request.forecast_periods,
            'mode': request.mode
        }
            
    except Exception as e:
        error_details = traceback.format_exc()
        print(f"Full error traceback:\n{error_details}")
        raise HTTPException(status_code=500, detail=f"Quantile calculation error: {str(e)}")


def _json_value(value):
    """JSON cannot carry NaN or NumPy numbers. Empty stays null, not 0."""
    if value is None:
        return None
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return int(value)
    try:
        import numpy as np
        if isinstance(value, np.ndarray):
            return [_json_value(item) for item in value.tolist()]
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            number = float(value)
            if math.isnan(number) or math.isinf(number):
                return None
            return number
    except Exception:
        pass
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if hasattr(value, 'isoformat'):
        try:
            return value.isoformat()[:10]
        except Exception:
            return str(value)
    return value


def _json_records(frame: pd.DataFrame) -> list[dict]:
    """Turn a safety-stock frame into JSON rows. Empty values stay null, not 0."""
    if frame is None or frame.empty:
        return []
    return [_json_value(record) for record in frame.to_dict(orient='records')]


def _failure_detail(exc: Exception, label: str) -> str:
    """Log the full traceback and return a short sentence for the screen."""
    logger.exception("%s failed", label)
    print(traceback.format_exc())
    text = str(exc).strip() or type(exc).__name__
    return f"{label}: {text[:300]}"


@router.post("/safety_stock")
def calculate_safety_stock(request: SafetyStockRequest):
    """Safety stock from the chosen forecast's test errors. One place, used by the app."""
    try:
        _reject_timegpt(request)
        df_his = pd.DataFrame(request.sim_input_his)
        if df_his.empty:
            return {'now': [], 'monthly': []}
        df_his['day'] = pd.to_datetime(df_his['day'])
        df_his, freq_req = _normalize_and_aggregate_history(df_his, request.freq)
        df_his = _align_easter_history(df_his, request.easter_item_ids, request.history_end)
        metric = request.auto_model_metric or 'wape_bias'
        cv_h_eff = int(request.auto_model_cv_h) if request.auto_model_cv_h is not None else int(min(request.forecast_periods, max(1, int(request.season_length))))
        cv_h_eff = max(1, cv_h_eff)
        if request.auto_model_n_windows is None:
            n_windows = int(max(1, math.ceil(max(1, int(request.season_length)) / float(cv_h_eff))))
            n_windows = min(n_windows, 24)
        else:
            n_windows = int(max(1, request.auto_model_n_windows))
        forecaster = ClassicalForecasts(
            mode=request.mode,
            local_model=request.local_model,
            season_length=request.season_length,
            freq=freq_req,
        )
        final = pd.DataFrame(request.final_forecast) if request.final_forecast else None
        now, monthly = forecaster.safety_stock(
            df_his,
            request.days,
            request.service_level,
            start_date=request.start_date,
            history_end=request.history_end,
            final_forecast=final,
            h=request.forecast_periods,
            metric=metric,
            cv_h=request.auto_model_cv_h,
            n_windows=n_windows,
            lookback_days=request.auto_model_lookback_days,
            lookback_periods=request.auto_model_lookback_periods,
            locked_model=request.model_by_item,
        )
        return _json_value({'now': _json_records(now), 'monthly': _json_records(monthly)})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=_failure_detail(exc, "Safety stock error")) from exc