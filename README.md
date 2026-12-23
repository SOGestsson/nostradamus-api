Read `docs/SYSTEM.md` first.

# Inventory Simulation API

FastAPI application for inventory optimization and forecasting using Monte Carlo simulations.

## Features

- **Modular API Structure**: Clean separation of concerns with `api/` directory
- **Type Safety**: Pydantic models for request/response validation
- **Versioned Endpoints**: API v1 at `/api/v1/simulation/*`
- **Comprehensive Documentation**: Auto-generated OpenAPI docs at `/docs`
- **Clean JSON Schema**: V2 format with proper integer types and no CSV artifacts

## Project Structure

```
Nostradamus_api/
├── main.py                      # FastAPI app entry point
├── api/
│   ├── __init__.py             # Package marker
│   ├── deps.py                 # Shared dependencies (build_dataframes)
│   ├── models.py               # Pydantic request/response models
│   └── v1/
│       ├── __init__.py         # V1 router aggregator
│       └── simulation.py       # Simulation endpoints
├── inventory_algorithm/         # Core simulation logic
│   ├── inventory_opt_and_forecasting_package.py
│   ├── inventory_simulator.py
│   └── ...
├── all_sim_input_data.v2.json  # Clean JSON input data
├── test_api.sh                 # API test script
├── API_TESTING.md              # Detailed testing guide
├── Pipfile                     # Dependencies
└── requirements.txt            # Requirements export
```

## Quick Start

### 1. Install Dependencies

```bash
pipenv install
```

### 2. Start the Server

```bash
pipenv run python -m uvicorn main:app --reload --port 8000
```

### 3. Access API Documentation

Open your browser:
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc


### 4. Test the API

```bash
./test_api.sh
```

## API Endpoints

### Health & Status

- `GET /` - Root endpoint with API info
- `GET /health` - Health check

### Simulation (v1)

- `POST /api/v1/simulation/simulate` - Full simulation with complete results
- `POST /api/v1/simulation/histo_buy` - Simulation with histogram only

## Usage Examples

### Full Simulation

```bash
curl -X POST http://localhost:8000/api/v1/simulation/simulate \
  -H "Content-Type: application/json" \
  -d @all_sim_input_data.v2.json
```

Response includes:
- `histogram_data`: Purchase frequency distribution
- `histogram_info`: Statistical summary (mean, median, mode, std_dev)
- `full_results`: Complete simulation output

### Histogram Only

```bash
curl -X POST http://localhost:8000/api/v1/simulation/histo_buy \
  -H "Content-Type: application/json" \
  -d @all_sim_input_data.v2.json
```

Lighter response with only histogram data.

## Request Parameters

```json
{
  "sim_input_his": [...],           // Historical sales data
  "sim_rio_items": [...],           // Item configuration
  "sim_rio_item_details": [...],    // Vendor details
  "sim_rio_on_order": [...],        // Outstanding orders
  "number_of_days": 900,            // Simulation period
  "number_of_simulations": 1000,    // Monte Carlo runs
  "service_level": 0.95             // Target service level (95%)
}
```

## JSON Schema V2

The V2 JSON format uses clean data types:

- ✅ Integer IDs: `31` (not `31.0`)
- ✅ No CSV artifacts: No `Unnamed: 0` columns
- ✅ Proper types: Dates as strings, numbers as integers/floats

To convert V1 to V2:

```bash
pipenv run python scripts/convert_to_v2.py
```

## Development

### Adding New Endpoints

1. Create functions in `api/v1/simulation.py`
2. Use `@router.post()` or `@router.get()` decorators
3. Import dependencies from `api.deps`
4. Define models in `api.models`

Example:

```python
from fastapi import APIRouter
from api.deps import build_dataframes
from api.models import SimulationRequest

router = APIRouter()

@router.post("/my-endpoint")
def my_endpoint(request: SimulationRequest):
    dfs = build_dataframes(request)
    # ... your logic
    return {"result": "data"}
```

### Running Tests

```bash
# Make script executable (first time only)
chmod +x test_api.sh

# Run tests
./test_api.sh
```

## Architecture

### main.py
Slim FastAPI application entry point:
- Creates app instance
- Includes v1 router with `/api/v1` prefix
- Defines root and health endpoints

### api/deps.py
Shared utilities:
- `build_dataframes()`: Converts JSON to pandas DataFrames with type coercion

### api/models.py
Pydantic models:
- `SimInput`: Base simulation input
- `SimulationRequest`: Full request with parameters

### api/v1/simulation.py
Simulation endpoints:
- `/simulate`: Full results
- `/histo_buy`: Histogram only

### api/v1/__init__.py
Router aggregation:
- Combines all v1 endpoints
- Exports single `router` for main.py

## Dependencies

- **FastAPI 0.121.3**: Web framework
- **Pandas 2.3.3**: Data manipulation
- **Pydantic 2.12.4**: Data validation
- **uvicorn 0.38.0**: ASGI server

## Forecast and safety stock

These endpoints are the forecast API used by M7. The simulation endpoints above are a separate first API.

- `POST /api/v1/forecast/generate` — monthly or daily forecast. Optional `days`, `service_level`, `start_date` and `final_forecast` add safety stock from the same engine run. Without `days`, the answer is a forecast only.
- `POST /api/v1/forecast/generate_async` — the same request and answer, off the event loop.
- `POST /api/v1/forecast/generate_job` — the same request as a background job.
- `POST /api/v1/forecast/safety_stock` — safety stock for a change on one item. The full M7 run uses `/generate` with `days`.

Missing safety stock is null, never 0. If only the safety stock part fails, `/generate` still returns the forecast and `safety_stock_error`.

## Known test failures

These tests in `tests/` fail today. Do not change the engine or the tests to make them pass unless Pálmi asks.

- `tests/test_auto_model_event_seasonal.py::test_event_seasonal_fires_on_recurring_december_peaks`
- `tests/test_auto_model_event_seasonal_dead_zone.py::test_event_seasonal_29m_two_summer_peaks_produces_peaked_jul_forecast`
- `tests/test_auto_model_event_seasonal_dead_zone.py::test_broad_summer_hump_28m_produces_peaked_jul_forecast`
- `tests/test_auto_model_event_seasonal_dead_zone.py::test_broad_summer_hump_28m_with_n_windows_1_picks_seasonal`
- `tests/test_auto_model_event_seasonal_dead_zone.py::test_event_seasonal_29m_with_leading_zeros_produces_peaked_jul_forecast`
- `tests/test_auto_model_event_seasonal_dead_zone.py::test_dead_zone_does_not_fire_on_non_event_seasonal`
- `tests/test_auto_model_ma_family.py::test_auto_model_level_shift_cohort_prefers_ma_family`
- `tests/test_auto_model_stable_tail.py::test_forecast_after_level_drop_follows_the_recent_level`
- `tests/test_on_order_date_parsing.py::test_on_order_mixed_iso_dates_map_to_sim_delivery`
- `tests/test_panel_pre_gap_trim.py::test_year_gap_summer_seasonal_item_recovers_seasonal_pick`

## Documentation

- [API_TESTING.md](API_TESTING.md) - Comprehensive testing guide
- [/docs](http://localhost:8000/docs) - Interactive Swagger UI
- [/redoc](http://localhost:8000/redoc) - ReDoc documentation

## Troubleshooting

### uvicorn not found
Use: `pipenv run python -m uvicorn main:app --reload --port 8000`

### Import errors
Run from project root directory where `main.py` is located.

### JSON file not found in curl
Use absolute path: `-d @/full/path/to/all_sim_input_data.v2.json`

## License

[Add your license here]

## Authors

[Add authors here]
