# api/models.py - Fixed version
"""
Pydantic models for API requests and responses.

When an endpoint has a response_model: update the model and the code that builds
the response together (build the return by instantiating the model); use
extra='forbid' on response models so tests can validate the live response.
"""
from typing import List, Dict, Any, Optional

from pydantic import BaseModel, ConfigDict, Field, AliasChoices

class CoreSimInput(BaseModel):
    """Core input model for simulation data, used in both SimInput and SimulationRequest."""
    inv_df: List[Dict[str, Any]]

class SimInput(BaseModel):
    """Input model for simulation data containing historical sales and item configuration."""
    sim_input_his: List[Dict[str, Any]]
    sim_rio_items: List[Dict[str, Any]]
    sim_rio_item_details: List[Dict[str, Any]]
    sim_rio_on_order: List[Dict[str, Any]]


class SimulationRequest(BaseModel):
    """Request model for simulation execution with configurable parameters."""
    sim_input_his: List[Dict[str, Any]]
    sim_rio_items: List[Dict[str, Any]]
    sim_rio_item_details: List[Dict[str, Any]]
    sim_rio_on_order: List[Dict[str, Any]]
    number_of_days: int = 900
    number_of_simulations: int = 1000
    service_level: float = 0.95
    random_seed: Optional[int] = None


class ForecastRequest(BaseModel):
    """Request model for generating forecasts."""
    sim_input_his: List[Dict[str, Any]]  # Historical sales data with item_id, actual_sale, day
    forecast_periods: int = 30  # Number of periods to forecast
    mode: str = 'local'  # 'local' or 'timegpt'
    local_model: str = 'auto_arima'  # Model type for local mode
    season_length: int = 12  # Seasonality period
    freq: str = 'D'  # 'D'=daily; 'M'/'MS'/'ME'=monthly (first day of month only); 'W'=weekly
    api_key: Optional[str] = None  # For TimeGPT mode
    quantiles: Optional[List[float]] = None  # For TimeGPT quantile forecasts

    # Optional tuning knobs for local_model='auto_model'
    auto_model_metric: Optional[str] = None  # 'robust'|'rmse'|'mae' (default handled in endpoint)
    auto_model_cv_h: Optional[int] = None  # CV horizon per window (periods)
    auto_model_n_windows: Optional[int] = None  # Number of rolling CV windows
    auto_model_lookback_days: Optional[int] = None  # Use only last N days per item
    auto_model_lookback_periods: Optional[int] = None  # Use only last N observations per item

    # Last closed month (YYYY-MM-01). Every item's forecast starts the month after.
    history_end: Optional[str] = None
    # Easter items the user has ticked. Monthly local forecasts move their history
    # onto the coming Easter. Empty / omitted leaves every item unchanged.
    easter_item_ids: Optional[List[str]] = Field(
        default=None,
        validation_alias=AliasChoices(
            'easter_item_ids', 'easterItemIds', 'paskavara_item_ids', 'paskavaraItemIds'
        ),
    )
    # Optional safety stock on the same call. Omit days: the answer stays a forecast only.
    # Same meaning as POST /safety_stock. Other setups keep sending no days.
    days: Optional[Any] = None
    service_level: Optional[Any] = None
    start_date: Optional[str] = None
    final_forecast: Optional[List[Dict[str, Any]]] = None


class SafetyStockRequest(BaseModel):
    """Ask the engine for safety stock. The app sends finished days per item."""
    sim_input_his: List[Dict[str, Any]]
    days: Dict[str, Any]
    service_level: Optional[Any] = None
    start_date: Optional[str] = None
    history_end: Optional[str] = None
    final_forecast: Optional[List[Dict[str, Any]]] = None
    forecast_periods: int = 12
    season_length: int = 12
    freq: str = 'M'
    mode: str = 'local'
    local_model: str = 'auto_model'
    auto_model_metric: Optional[str] = None
    auto_model_cv_h: Optional[int] = None
    auto_model_n_windows: Optional[int] = None
    auto_model_lookback_days: Optional[int] = None
    auto_model_lookback_periods: Optional[int] = None
    # Easter items the user has ticked. Their history is lined up on the coming
    # Easter before safety stock is calculated. Empty leaves the history as sent.
    easter_item_ids: Optional[List[str]] = None
    # Model already chosen for the item. A service-level change reuses it instead of searching again.
    model_by_item: Optional[Dict[str, str]] = None


class ForecastResponse(BaseModel):
    """Response model for forecast results."""
    item_id: int | str
    forecast: List[float]
    forecast_dates: List[str]
    model_used: str


class ForecastDailyItemResponse(BaseModel):
    """One item in the response of POST /forecast/generate_daily (daily-level forecast + variance).
    Rule: when changing this, update the endpoint that builds the response so they stay in sync.
    """
    model_config = ConfigDict(extra='forbid')
    item_id: int | str
    forecast_dates: List[str]
    forecast: List[float]
    variance: List[float]
    model_used: Optional[str] = None
    periods_forecasted: Optional[int] = None
    error: Optional[str] = None


class ForecastDailyResponse(BaseModel):
    """Response model for POST /forecast/generate_daily.
    Rule: when changing this, update the endpoint that builds the response so they stay in sync.
    """
    model_config = ConfigDict(extra='forbid')
    forecasts: List[ForecastDailyItemResponse]
    total_items: int
    mode: str
    model: str
    periods: int
    frequency: str


class LightGPTForecastRequest(BaseModel):
    """Request model for LightGPT batch forecasting."""
    model_config = ConfigDict(populate_by_name=True)

    sim_input_his: List[Dict[str, Any]]  # Historical sales with item_id, day, actual_sale, optional drivers
    item_attributes: Optional[List[Dict[str, Any]]] = None  # Item metadata (brand, category, etc.)
    external_drivers: Optional[List[Dict[str, Any]]] = None  # External regressors (price, promotion, etc.)
    freq: str = 'D'  # 'D'=daily, 'M'=monthly (treated as month-start internally)
    forecast_periods: int = 30

    model: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices('model', 'nixtla_model', 'nixtlaModel'),
    )

    api_key: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices('api_key', 'apiKey', 'nixtla_api_key', 'nixtlaApiKey', 'NIXTLA_API_KEY'),
    )

    exogenous_columns: Optional[List[str]] = Field(
        default=None,
        validation_alias=AliasChoices('exogenous_columns', 'exogenousColumns'),
    )

    forecast_type: str = 'batch'  # 'batch', 'cross_learning', 'hierarchical', 'scenarios'
    group_column: Optional[str] = None  # For cross_learning: 'brand', 'category', etc.
    hierarchy: Optional[List[str]] = None  # For hierarchical: ['brand', 'category', 'item_id']
    scenarios: Optional[Dict[str, List[Dict[str, Any]]]] = None  # For scenario analysis


class LightGPTResponse(BaseModel):
    """Response model for LightGPT forecasts."""
    forecasts: List[Dict[str, Any]]
    total_items: int
    forecast_type: str
    periods: int


class LightGBMTrainRequest(BaseModel):
        """Request model for training a monthly LightGBM model.

        Canonical format:
        - Wide history in `sim_input_his` with columns:
            item_id, day, actual_sale, plus optional wide regressors (support series).

        Optional:
        - `item_attributes` for static item metadata (category, brand, etc.).
        - `external_drivers` for long-format drivers; converted to wide on ingest.
        """

        customer_id: str
        store_root: Optional[str] = None

        sim_input_his: List[Dict[str, Any]]
        item_attributes: Optional[List[Dict[str, Any]]] = None
        external_drivers: Optional[List[Dict[str, Any]]] = None

        # Monthly-only for now; 'M' treated as month-start ('MS') internally
        freq: str = 'M'
        forecast_periods: int = 12

        # If provided, restrict which wide columns are treated as exogenous
        exogenous_columns: Optional[List[str]] = None

        # Optional detrending (helps avoid flat forecasts on trending series)
        # Supported: 'auto' (default), 'none', 'linear', 'log1p_linear'
        detrend_method: str = 'auto'

        # Registry
        model_version: Optional[str] = None
        status: str = 'staging'  # staging|prod|archived
        notes: Optional[str] = None

        # Guardrails
        min_history_points: int = 24
        min_improvement: float = 0.02

        # LightGBM knobs (useful for short/low-data series)
        lgbm_min_data_in_leaf: int = 50
        lgbm_min_data_in_bin: int = 1

        # Optuna hyperparameter tuning
        tune_hyperparameters: bool = False
        optuna_n_trials: int = 30
        optuna_timeout: int = 300

        required_driver_columns: Optional[List[str]] = None


class LightGBMBatchForecastRequest(BaseModel):
        """Request model for batch forecasting with a trained LightGBM model."""

        customer_id: str
        store_root: Optional[str] = None

        sim_input_his: List[Dict[str, Any]]
        item_attributes: Optional[List[Dict[str, Any]]] = None
        external_drivers: Optional[List[Dict[str, Any]]] = None

        # Monthly-only for now; 'M' treated as month-start ('MS') internally
        freq: str = 'M'
        forecast_periods: int = 12
        exogenous_columns: Optional[List[str]] = None

        # If omitted, the model's saved detrend settings apply.
        detrend_method: Optional[str] = None

        # Which registered model to use
        model_version: Optional[str] = None
        status: str = 'prod'


