# How the system works

Status 23 December 2026. For everyone who works on the code, people and agents.

**If this file, another document and the code disagree, tell Pálmi or Sigurður and wait.**
Do not assume that any of them is right, and do not change one to match another.

"Today" below means checked in the code. "Decided" means Pálmi or Sigurður has decided it,
but it is not built yet. Build it only when a message from Pálmi or Sigurður asks for it,
and then change the text here.

Pálmi and Sigurður have the same rights in this file.

## The parts

| Repo | What it is | Main files for M7 |
|---|---|---|
| `purch_sys_customers` | The web app (React, Vite), shared by every setup | `src/m7/forecastStore.js` (runs, saving, export files), `src/m7/liveData.js` (reads tables, builds history), `src/m7/M7HistoryChart.jsx` (graph) |
| `nostra-mysql-demo` | The database API: login, users, tables, ERP connector | `app/main.py`, `app/auth.py`, `app/m7_access.py`, `app/m7_schema.py`, `app/m7_ax_sync.py`, `app/ax_sql/` |
| `nostradamus-api` | The forecast API | `api/v1/forecast.py`, `api/models.py`, `api/security.py`, `inventory_algorithm/classical_forecasts.py`, `inventory_algorithm/easter_shift.py` |

The forecast API has no database. All data comes in the request and all results
go back in the answer. The app saves them through the database API.
(`/generate_job` keeps its result for 7 days in Redis. M7 does not use it.)

The purchasing pages also call a separate simulation service at
`/pipeline-proxy`. The M7 pages do not use it today. Planned: parts of it will be
used for Brimborg.
See `purch_sys_customers/docs/simulation-performance.md`.

The Spá tab and Classical inv sim on the item page use the same forecast engine
as M7 Spá: `POST /api/v1/forecast/generate` with `local_model=auto_model`. The
model is chosen by that competition, not by the item's seasonal, trend or flat
class, and the page has no model dropdown. The item header shows Forecasting
Method from that forecast: `flat_line` when the monthly forecast is flat,
otherwise `seasonal` or `trend` from the model that was chosen. Other controls, such as forecast
length and history length, stay. The same call returns safety stock. `days` is
lead time plus order frequency (Pöntunartíðni). Missing lead time, order
frequency or service level uses 30, 30 and 95%. The service level is the
value in the item page settings. Changing it recalculates the safety stock
and the upper bound on Spá and Classical inv sim. The graph draws the monthly
safety stock as "Reiknaðar öryggisbirgðir". Classical inv sim buys up to the
highest interpolated safety stock over the coming lead time plus order
frequency. The monthly values are the anchors on the 1st. A missing month is
not treated as 0.

The Sjálfvirkt tab runs a 30-period forecast after Vista og keyra. If that
forecast is a flat line, the tab shows Monte Carlo. Otherwise it shows
Classical inv sim. When Classical inv sim is on that chart, the graph draws
the monthly safety stock as "Reiknaðar öryggisbirgðir". On BC, a checkbox on
that tab draws both inventory series on the same chart. The checkbox is off
by default, so the tab still shows the auto choice. When the checkbox is on,
the same safety stock line is drawn.

## Setups on the same code

Each company has its own database. The login and the page ticks per database
decide what a user can open.

| Database | What it is |
|---|---|
| `consumables` | Icelandair, production, used every day. Purchasing pages. |
| `demo` (`smart_stock`) | Demo of the purchasing pages |
| `drilling` | Another company, not M7 |
| BC pages | Business Central |
| `goa` | Góa, M7 pages. ERP data for Góa is read into this database only. |
| `kfc` | KFC, M7 pages. ERP data for KFC is read into this database only. No daily read yet. |

- Never change tables or columns in `consumables`, `demo` or `drilling`.
- A change to shared code (login, layout, table API, forecast API) reaches all
  setups. Say which ones before you make it.

## Purchasing chat

Today: `consumables`, `demo` (`smart_stock`), `drilling` and `bc` have a Chat
page that is only the assistant. It reads the signed-in database with the
purchasing MCP tools. Optimal Plan stays as it is. `goa` and `kfc` do not show
this page. `list_zero_stock` lists items whose stock is 0.

## Development and deployment are separate

This file is about the code. Development runs on Pálmi's Mac with a copy of
Góa's data, and nothing done there touches a customer.
How a customer server is built is described only in
`purch_sys_customers/deploy/m7/` (Docker). Do not mix the two, and do not
deploy unless Pálmi or Sigurður asks.

## Logins

| Login | Can open |
|---|---|
| Platform admin | Every database. Ticks pages, creates any user. |
| M7 admin | Every database marked `product = m7`, so both `goa` and `kfc`. Creates company users for them. Only for M7's own people. |
| Company user | One database and the pages ticked for it. Customer staff. |

## M7 pages

- **M7 spá**: item list, item page with graph, final forecast per month, export.
- **M7 stillingar**: class rules, ERP connection, forecast settings, export.
  The settings describe this installation only. No customer names.
- **Notendur**: users.

## Data in

The connector reads the ERP into the company's database. ERP rules are applied
there, never in the forecast API.
- Only items planned by period have coverage days. Other items get 0. A period
  item without days is stored as empty.
- Negative sales months are returns. They are stored and shown as they are, and
  sent to the forecast as 0.

## A forecast run

Today:
1. The app builds the history per item: own sales plus linked items, or
   production usage, or shipments for a distribution centre.
2. `POST /api/v1/forecast/generate` with the history, and with `days`,
   `service_level`, `start_date` and `final_forecast` when safety stock is
   calculated. The engine runs once. The app saves the forecast and the safety
   stock.
3. In `final_forecast` the app sends only months with a hand-typed quantity or
   markaðsinngrip. The API uses its own forecast for the other months.
4. If only safety stock fails, the app saves the forecast, keeps the old safety
   stock and shows the error.
5. When service level, production days or a forecast month is changed on one
   item, the app calls `/safety_stock` for that item with its stored model.
6. A stored forecast is replaced only when a new one is saved for the same
   item. Nothing is removed otherwise. The same rule applies to the calculated
   safety stock: it is replaced only when a new number is saved. After a run,
   the message lists items that were in the run but got no new forecast, for
   example "Ekki uppfært, engin saga: 11279." If there are more than 10, the
   message shows the first 10 and the total number. A failed call changes
   nothing. A location run replaces only that location's forecast.

Without `days`, `/generate`, `/generate_async` and `/generate_job` answer as a
forecast only. Other setups use the same API that way.

The app sends no API key. The forecast API is only open without a key when no
partner keys are set. This must be solved before the API is moved to the cloud.

## Final forecast per month

Today. A hand-typed quantity always wins over markaðsinngrip: in the export,
in the graph and in every calculation of need.

Items that are forecast:

| The month has | Screen, graph, stock projection, safety stock | Forecast file |
|---|---|---|
| Hand-typed quantity (with or without markaðsinngrip) | The hand-typed quantity | The hand-typed quantity |
| Only markaðsinngrip | The markaðsinngrip quantity | 0, because the ERP has it already and adds it |
| Neither | Forecast from the model | Forecast from the model |

Items that are not forecast ("Ekki spáð", by class or by item). The model
forecast can still be run and seen on the item page as the line "Spá". It is
never exported, and never counts as Lokaspá or in calculations of need, except
safety stock. The model forecast is used only to calculate safety stock, and
only where the month has no hand-typed quantity or markaðsinngrip.

| The month has | Screen, graph, stock projection | Safety stock | Forecast file |
|---|---|---|---|
| Hand-typed quantity (with or without markaðsinngrip) | The hand-typed quantity | The hand-typed quantity | The hand-typed quantity |
| Only markaðsinngrip | The markaðsinngrip quantity | The markaðsinngrip quantity | 0, because the ERP has it already and adds it |
| Neither | Empty | The model forecast | Empty |

- The file must have 0 in a month with only markaðsinngrip, never an empty field.
- Some customers stop using markaðsinngrip and type quantities in the app
  instead. Those quantities must always be exported.
- Markaðsinngrip is being phased out. When a customer moves an item to hand-typed
  quantities, the old lines are removed in the ERP. The app needs no logic for it.

The stock projection also skips the final quantity in months up to the last one
with planned usage from the ERP. Whether that is right is not decided.

## Forecast engine

- Items are grouped as season, trend or neither. A few fast models per group
  compete with SeasonalAverage, which is replaced only by a clear winner.
- The model per item is stored and shown. No ARIMA, no combination as standard.
- 36 months of history is the default setting.
- Easter: only items the user ticks. Never tick or detect them automatically.

## Safety stock

- Calculated only in the forecast API, from the test errors of the chosen model.
- `days` = lead time + coverage. Without lead time, the item's production time
  is used, then the general production time from the settings.
- Today: without coverage days, a default from the settings is used, 30 days
  to start with. The item page says when that default is used. A stored 0 stays
  0: those items are not planned by period. The connector still stores empty
  coverage as empty.
- Service level per item. Empty means the company setting, then 95%.
- `now` is the value to export. `monthly` is for the graph.
- `safety_stock_check` warns the planner. Numbers are not corrected.
- Missing is never 0.
- For an item that is not forecast, safety stock still uses the model forecast
  in a month with no hand-typed quantity or markaðsinngrip.

## Export files

Which items go into each file is controlled in the app, by class rules and
settings per item.

| Button | File | Today |
|---|---|---|
| Flytja út spá | `spa.csv`, final forecast per month | The table above. A month with only markaðsinngrip is 0. An item that is not forecast, with neither a hand-typed quantity nor markaðsinngrip, has an empty field. Every month is a whole number. Empty stays empty and 0 stays 0. Stored numbers and the screen do not change. |
| Same file, optional safety stock column | | Hand value, otherwise the number from the forecast API. Empty if there is none. A written number is a whole number. |
| Flytja út öryggisbirgðir | `oryggisbirgdir.txt` | Hand value, otherwise the number from the forecast API. Items without a number are left out and listed on screen. Never 0 for a missing number. |

## Rules

1. No ERP names, customer names or item numbers in the forecast API or shared code.
2. Do not change how the app looks unless Pálmi or Sigurður asks. Graph rules:
   `purch_sys_customers/docs/m7-chart-rules.md`.
3. Imported ERP data, such as ABC, is not changed in the app.
4. Apply engine changes as diffs against the current code and run all tests.
   Never copy whole files over.
5. Show the diff before merging.
6. Update this file in the same change when the system changes.

## Other documents

| Document | Status |
|---|---|
| `M7_Spar_umfangslysing_v2.docx` | The scope agreed for the forecast. Not in the repos. Not compared with this file yet. |
| `m7-chart-rules.md` | Current |
| `m7-forecast-handoff.md` | Pages and logins are right. If this file and another document disagree, ask Pálmi or Sigurður. |
| `README`, `ARCHITECTURE`, `API_TESTING`, `RESTRUCTURING` in `nostradamus-api` | The README lists the forecast and safety stock endpoints. ARCHITECTURE, API_TESTING and RESTRUCTURING only describe the first simulation API. |

Pálmi keeps the test results for model selection, Easter and safety stock outside
the repos. Ask him if you need them. Older work orders are no longer valid.
