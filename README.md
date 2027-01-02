# Day-Ahead Power Trading Project

Transfer-learning 15-minute day-ahead electricity-price forecasting, physical battery optimization, and synthetic proprietary-position research with DK1 imbalance settlement.

Live dashboard: https://greneportfolio.vercel.app/

## Visitor analytics (PostHog)

The public dashboard tracks pageviews, page leaves, and interactions with the
[PostHog JavaScript SDK](https://posthog.com/docs/libraries/js). Tracking runs only
on Vercel production deployments with valid settings. Local development, previews,
and deployments without configuration send no analytics.

To activate:

1. Create a PostHog project and copy its public project token from Project settings
   (`phc_...`, **not** a personal API key).
2. In the Vercel project's **Settings > Environment Variables**, add these for
   **Production**:
   - `POSTHOG_PROJECT_TOKEN`: the public project token.
   - `POSTHOG_HOST`: `https://eu.i.posthog.com` for EU projects, or
     `https://us.i.posthog.com` for US projects.
3. Deploy this version, or redeploy after changing the environment variables.
4. Visit the production dashboard with an ad blocker disabled for the test and
   confirm a `$pageview` in PostHog's live events. Open **Web analytics** for visitor
   counts, pageviews, referring sites, and visit duration. These are visits recorded
   after activation; historical visits cannot be recovered by this integration.

**Ignoring your own visits.** Open any page once with `?internal=1` (for example `greneportfolio.vercel.app/?internal=1`) in each browser you use. That browser is then remembered as internal (in its local storage) and every event it sends, including the first pageview and session replay data, carries `internal_user = true`; `?internal=0` undoes it. In PostHog, go to Settings > Project > Filter out internal and test users and add the event property filter `internal_user` *is not set*, then switch the filter on in Web analytics and insights. Visits are still recorded, just left out of filtered views. Clearing site data, a private window or a new browser starts unmarked.

**Tracking visits from a CV.** Link the project as `greneportfolio.vercel.app/cv/<application>` (for example `/cv/orsted`), or plain `/cv`. `vercel.json` redirects these to the landing page with `utm_source=cv`, `utm_medium=pdf` and `utm_campaign=<application>` (plain `/cv` uses `cv`), which PostHog records on the visit, so Web analytics shows how many visits came from which CV. The redirect is temporary (307), so the target can change later. The browser remembers the link, so later visits without it carry `cv_campaign=<application>`. A PostHog workflow, "Email me when a CV visitor opens the site", sends one email per such visit and skips browsers marked internal.

`/api/analytics-config` exposes only the public token and ingestion host. Analytics
loads independently of the dashboard, so blocked requests or PostHog outages do
not stop charts or calculations. Automatic interaction capture, session recordings,
dead-click tracking, and heatmaps are enabled. Session replay masks all input values;
console logs, automatic exceptions, performance capture, and surveys are disabled.
PostHog project settings control recording sampling and canvas capture. The SDK
retains anonymous browser identifiers using its default persistence to count returning
visitors; no login identity is sent. Recordings begin after activation and cannot
reconstruct earlier visits. In Session replay, clear device filters to see both
desktop and mobile visitors.

The dashboard opens from precomputed battery and Prop snapshots, so visiting or refreshing the
site does not rerun the strategy grids. Changing controls keeps the displayed snapshot in place and marks
the settings as pending; `Compare strategies` is the explicit recalculation action. Strategy selection is
instant because each comparison response contains the plotted series for every available strategy.

The live dashboard offers two trading setups. `Physical battery` defaults to 85% round-trip efficiency and a 2026 DK1 distribution-connected fee assumption: 115.41 DKK/MWh while charging and 10.71 DKK/MWh while discharging. `Prop proxy` maps buy/charge signals to long day-ahead positions and sell/discharge signals to short positions, with editable capital, position size, transaction cost, and daily loss limit.

The Prop setup uses one daily position lifecycle. Positions use the next observed day-ahead price move as a synthetic approximation of a pre-delivery close because historical intraday execution prices are unavailable. At the final DK1 interval of every local day, any remaining position is forced flat at the realized imbalance price: a residual long settles on `imbalance price - day-ahead price`, while a residual short settles on `day-ahead price - imbalance price`. That settlement costs 1 DKK/MWh (eSett charges 0.133 EUR/MWh in Denmark) in place of the trading cost.

The prop setup is deliberately labeled as a synthetic research proxy. The thesis dataset does not contain historical intraday entry or exit quotes, bid/ask spreads, margin, collateral, or liquidity, so its PnL is not presented as executable Nord Pool spot arbitrage. The end-of-day fallback uses historical Energinet DK1 settlement prices, but realizing that settlement requires physical flexibility or a balance-responsible-party arrangement; activation, metering, collateral, nominations, BRP fees, and market impact are not modeled.

Prices and forecasts are converted from EUR/MWh to DKK/MWh for every setup, with the interval exchange rates implied by matching Energinet EUR and DKK fields, because all fees and costs are in DKK. (Until December 2026 the battery comparison used the thesis EUR series against DKK fees, which made fees weigh about seven times too much; its saved results were rebuilt.) Imbalance data does not enter the battery calculation. The dashboard keeps day-ahead prices and forecasts together, and renders the aligned imbalance price in its own chart. The displayed model MAE and RMSE remain in the original EUR/MWh units used to train and evaluate the thesis models.

Its default evaluation mode reserves the final ten complete DK1 calendar days as a chronological holdout: every strategy searches its parameter grid for the highest net cashflow on all earlier available observations, then the dashboard ranks strategies, calculates daily Sharpe, and shows trade logs using only those ten unseen days. A fixed-default mode remains available for comparison.

This repo turns the thesis notebook into a maintainable project:

- hourly source ensemble trained before the 15-minute transition
- minute-0 feature mapping from 15-minute rows into hourly feature space
- hourly baseline forecast merged back to all 15-minute intervals
- residual transfer-learning model
- direct 15-minute benchmark model
- configurable chronological validation split: fixed ratio or final N days
- model-ranking metrics, coverage checks, leakage warnings, and ablation entry point
- forecast-driven battery arbitrage simulator
- asset-free long/short research proxy with capital return, transaction costs, loss limits, and a daily close deadline
- end-of-day fallback settlement using aligned Energinet DK1 prices and forecast-only signals
- separate perfect-foresight benchmarks for battery dispatch and the daily Prop settlement lifecycle
- selectable strategy suite with user-adjustable parameters
- live strategy selection with per-interval charge/discharge logs and CSV export
- DK1 actual-versus-prediction chart with charge and discharge execution markers
- empty battery at the start of every default simulation, avoiding free initial inventory
- predicted-best-hours strategy that pairs cheap forecast hours with later expensive hours only when the efficiency- and fee-adjusted paper spread is positive
- parameter sweep that finds the best cashflow setting for each strategy
- risk-adjusted strategy ranking, walk-forward validation, execution-cost stress testing, robustness grids, regime analysis, uncertainty diagnostics, and latest-decision output
- standalone HTML dashboard and markdown report

The code is research tooling, not financial advice or a production trading system. The current data is day-ahead price data, so execution-cost/slippage checks are proxy stress tests rather than true intraday order-book simulations.

## Ask the morning note (chat)

`assistant/` is a chat that answers questions from the project's own notes, prices and results. It runs as its own Docker container, apart from the site on Vercel.

| Part | What it does |
|---|---|
| `database.py`, `schema.sql` | Puts forecasts, prices, notes, orders and paper trading results in Postgres, from the files the site already publishes. Looks for new ones every half hour while in use. |
| `documents.py`, `search.py` | Splits the pages and morning notes into short texts and finds the right ones for a question. On Azure that is Azure AI Search with words and vectors together, otherwise full text search in Postgres. |
| `agent.py` | The model gets three tools: search the text, run a read-only SQL query, and test a trading rule with the strategy lab's own engine. It chooses which to use, for at most four rounds, and links to the texts it used. |
| `app.py`, `spending.py` | The web address, with a limit on questions per visitor and per day, and one at a time, and a stop when the model has cost 100 DKK in a month. The database is the big cost, 150 to 180 DKK a month with VAT (prices from December 2026), so the whole is about 250. `.github/workflows/ask-guard.yml` turns the app off if somebody keeps it awake for longer than Azure gives for free. |
| `azure/` | The Azure setup as code (Bicep): Azure OpenAI, AI Search, Container Apps and PostgreSQL, with managed identity in place of keys for the model and the search. |

The model writes its own SQL, so what protects the data is the database user it runs as: it can only read the public tables, for five seconds at a time.

Run it on your own computer, with the database, at http://localhost:8000:

```bash
docker compose up --build
```

Without a model it loads the data but cannot write answers; `compose.yaml` says which settings to give. To set it up on Azure, see `azure/setup.sh`. `.github/workflows/ask.yml` tests it against a real Postgres, builds the image, and puts new versions from `main` on Azure.

A change to the chat is started next to the live version on Azure and asked 22 questions with known answers (`tests/ask_quality.py`). The answers are worked out from the same data, and plain rules decide what is right. Visitors only get the new version if all 22 are right. The answers are shown under each run of the "Ask the morning note" workflow.

## Project Structure

```text
intraday-power-quant/
|-- configs/
|   |-- default.json
|   `-- jakob-local.json
|-- data/
|   |-- raw/
|   `-- processed/
|-- reports/
|-- outputs/
|-- scripts/
|-- src/intraday_power_quant/
|   |-- cli.py
|   |-- config.py
|   |-- dashboard.py
|   |-- data.py
|   |-- evaluation.py
|   |-- experiments.py
|   |-- imbalance_trading.py
|   |-- models.py
|   |-- optimization.py
|   |-- plots.py
|   |-- prop_trading.py
|   |-- research.py
|   |-- risk.py
|   |-- trading.py
|   |-- transfer.py
|   `-- validation.py
`-- tests/
```

## Data Inputs

The config resolves the source files from these candidate names:

```python
hourly_candidates = [
    "final_day_ahead_safe_modeling_dataset_hourly.csv",
    "final_day_ahead_safe_modeling_dataset.csv",
    "final_day_ahead_safe_modeling_dataset.xlsx",
]

min15_candidates = [
    "final_15min_day_ahead_safe_modeling_dataset.csv",
    "final_15min_day_ahead_safe_modeling_dataset.xlsx",
]
```

For this machine, `configs/jakob-local.json` points to the thesis folder on the Desktop. For a portfolio upload, place the data files under `data/raw/` or edit `configs/default.json`.

## Setup

From this folder:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e .
```

The Vercel API installs the lightweight base dependencies only. For a local
editable install that also includes the model-training stack, use:

```powershell
.venv\Scripts\python -m pip install -e ".[training,dashboard,dev]"
```

If `python` is not on PATH, use the Python executable you normally use for the thesis environment.

## Testing Window

The local config is set to test on the final 30 days of the 15-minute dataset:

```json
"test_split_method": "last_n_days",
"test_period_days": 30
```

With the current local data, that means:

```text
Train: 2025-10-09 through 2026-02-02 22:30:00
Test:  2026-02-02 22:45:00 through 2026-03-04 22:45:00
Rows:  2,881 test intervals, 100% 15-minute coverage
```

To return to the previous ratio-based validation, set:

```json
"test_split_method": "ratio",
"split_ratio": 0.85
```

## Fast Path: Build Report From Existing Outputs

This works from saved forecast and metric files without retraining the ML models:

```powershell
.venv\Scripts\python -m intraday_power_quant.cli --config configs/jakob-local.json report
```

Outputs:

- `reports/day_ahead_power_trader_project_dashboard.html`
- `reports/day_ahead_power_trader_project_report.md`

To refresh the default results bundled with the deployed dashboard after changing data or strategy code:

```powershell
.venv\Scripts\python scripts\build_saved_comparisons.py
```

To replace or extend the aligned Energinet DK1 imbalance extract, import it before rebuilding the snapshots:

```powershell
.venv\Scripts\python scripts\import_imbalance_prices.py "C:\path\to\ImbalancePrice.csv"
.venv\Scripts\python scripts\build_saved_comparisons.py
```

The importer validates DK1 coverage, a complete 15-minute time grid, duplicate timestamps, missing values, EUR/DKK consistency, and exact timestamp alignment with the saved forecast dataset.

## Dashboard Options

The static HTML dashboard needs no server and is the easiest artifact to share. A Streamlit app is also included for local exploration:

```powershell
.venv\Scripts\streamlit.exe run src\intraday_power_quant\streamlit_app.py
```

Use `outputs/model_run` as the results directory in the sidebar for the original full run. Use `outputs/model_run_last30` to inspect the final-month holdout run.

The Streamlit dashboard supports multiple dispatch strategies and day-ahead research checks:

- `Weekly average band`: uses a trailing moving average, normally the last week. Buy/charge when the forecast is `X` below the moving average, and sell/discharge when it is `X` above.
- `Forecast edge`: buy/charge when the 15-minute forecast is sufficiently below the hourly baseline, and sell/discharge when it is sufficiently above.
- `Volatility filtered average`: only trades the moving-average rule when rolling forecast volatility is high.
- `Forecast quantile`: buy/charge below the low forecast quantile and sell/discharge above the high forecast quantile.
- `Mean reversion`: uses a rolling forecast z-score and trades forecast extremes back toward the recent mean.
- `Momentum`: compares the current forecast with the forecast from a chosen lookback window, charging on downward momentum and discharging on upward momentum.
- `Momentum spread`: combines daily spread rank with momentum confirmation, so cheap intervals also need falling momentum and expensive intervals need rising momentum.
- `Channel breakout`: uses recent rolling high/low forecast channels and trades when the forecast breaks outside the channel.
- `Daily spread rank`: ranks forecast prices inside each day, charging in the cheapest forecast intervals and discharging in the most expensive intervals. It can require a minimum daily forecast spread before trading.
- `Ensemble agreement`: trades only when enough ensemble members agree that an interval is cheap or expensive.
- `Predicted best hours`: pairs cheap predicted hours with later expensive predicted hours only when the paper spread covers efficiency and fees.
- `Rolling price optimizer`: uses a discretized daily dynamic program to maximize predicted net cashflow while ending each day empty.
- `Uncertainty-aware optimizer`: penalizes or blocks trades when the available price forecasts disagree.
- `Degradation-aware optimizer`: includes a fixed battery-wear cost of 40 DKK per MWh charged and discharged in both optimization and realized PnL.
- `Wind signal`: uses only Energinet DK1 day-ahead wind level and ramp signals to choose actions.
- `Wind-confirmed optimizer`: permits predicted-price optimizer actions only when day-ahead wind conditions confirm them.

The deployed comparison reports setup-specific perfect-foresight benchmarks based on actual test prices.
The battery view optimizes the realized dispatch path. The Prop benchmark optimizes each day's realized
long/flat/short path, including switching costs and any final imbalance close. Both are labeled as hindsight opportunity
ceilings and are not ranked as tradable strategies. For each strategy, the site also calculates a zero-cost counterfactual while retaining battery
efficiency and degradation costs where applicable. In optimized mode, both cost-adjusted and zero-cost
potential are re-optimized on the test period and labeled as hindsight-only.

The `Quant research checks` panel adds:

- `Optimization`: best setting for every strategy by cashflow.
- `Risk`: best setting for every strategy by `cashflow - max drawdown`, plus Calmar, Sharpe-style, Sortino-style, profit-factor, and win-rate metrics.
- `Sharpe`: best setting for every strategy by annualized daily cashflow Sharpe proxy.
- `Walk-forward`: optimize on a rolling historical period, then evaluate on the next unseen period.
- `Costs`: fee/slippage proxy stress test.
- `Robustness`: daily-spread heatmap for nearby parameter settings.
- `Regimes`: performance by high/low daily spread, price level, weekday/weekend, and time of day.
- `Uncertainty`: residual bias, residual std, and post-hoc interval coverage.
- `Decision`: the latest day-ahead action, dispatch size, SOC, and signal reason.

For your example rule, use:

```text
Strategy: Weekly average band
Moving average days: 7
Buy below / sell above by X: 20
```

That means:

```text
Buy/charge when forecast <= last-week moving average - 20
Sell/discharge when forecast >= last-week moving average + 20
```

All strategy simulations use forecast prices for dispatch decisions and realized prices for cashflow.

When you choose a strategy in the sidebar, the dashboard shows only the important parameters for that strategy. Shared battery assumptions remain available for every strategy.

The dashboard also includes `Optimal settings by strategy`. This runs a compact grid search for every strategy, keeps the best cashflow setting for each one, and ranks the winners. It is a research/backtest optimizer over the selected test period, so treat it as a way to compare strategy behavior rather than as proof of future live PnL.

For `Daily spread rank`, the dashboard supports two rule styles:

```text
Percent rank:   charge when daily rank percentile <= X, discharge when rank percentile >= Y
Absolute rank:  charge when daily rank <= X, discharge when daily rank >= Y
```

Daily rank `1` is the cheapest forecast interval of the day. With 15-minute data, a full day usually has 96 ranks.

For confidence filtering, use:

```text
Strategy: Ensemble agreement
Minimum model agreement: 0.60
Limit model disagreement: optional
```

For the thesis-specific edge signal, use:

```text
Strategy: Forecast edge
Edge threshold: 5
Reference forecast: Hourly_Baseline
```

For the mixed volatility/average rule, use:

```text
Strategy: Volatility filtered average
Moving average days: 7
Volatility std days: 7
Minimum rolling std: 30
Buy below / sell above average by X: 0
```

That means:

```text
Only trade when rolling forecast std >= 30
Buy/charge when forecast <= rolling average - X
Sell/discharge when forecast >= rolling average + X
```

For the momentum/spread hybrid, use:

```text
Strategy: Momentum spread
Spread rank rule: Percent rank
Charge when daily rank <= percentile: 0.25
Discharge when daily rank >= percentile: 0.75
Minimum daily forecast spread: 20
Momentum lookback hours: 6
Momentum trigger: 5
Forecast smoothing hours: 1
```

That means:

```text
Buy/charge only when the interval is cheap within the day and momentum is falling by at least 5
Sell/discharge only when the interval is expensive within the day and momentum is rising by at least 5
Skip the day unless forecast max - forecast min >= 20
```

## Full Training Pipeline

```powershell
.venv\Scripts\python -m intraday_power_quant.cli --config configs/jakob-local.json check-data
.venv\Scripts\python -m intraday_power_quant.cli --config configs/jakob-local.json run
```

The full run writes:

- `outputs/model_run/hourly_baseline_minute0_predictions.csv`
- `outputs/model_run/transfer_15min_forecasts_detailed.csv`
- `outputs/model_run/transfer_15min_metrics_detailed.csv`
- `outputs/model_run/run_summary.json`
- `outputs/model_run/power_forecast_bundle.pkl`
- `outputs/model_run/model_gate.json`

## MLOps on AWS

The repository includes optional MLflow experiment tracking, a serializable forecasting bundle,
quality gates, production monitoring metrics, SageMaker training/inference entry points, conditional
Model Registry registration, batch transform, and CI. See [MLOPS_AWS.md](MLOPS_AWS.md) for setup and commands.

To explicitly build a final-30-day holdout run:

```powershell
.venv\Scripts\python.exe -m intraday_power_quant.cli --config configs/jakob-local.json run --output-dir outputs\model_run_last30
.venv\Scripts\python.exe -m intraday_power_quant.cli --config configs/jakob-local.json report --results-dir outputs\model_run_last30 --output-html reports\day_ahead_power_trader_project_dashboard_last30.html --output-report reports\day_ahead_power_trader_project_report_last30.md
```

Current final-30-day result:

```text
Best model by MAE: Hourly baseline only
MAE   17.1621
RMSE  23.6360
sMAPE 18.3946
R2     0.4802
```

The default champion column is `TL_Residual_Average`, because the thesis notebook output showed the simple-average residual transfer variant was the strongest result in the broader detailed comparison. You can override it:

```powershell
.venv\Scripts\python -m intraday_power_quant.cli --config configs/jakob-local.json run --champion TL_Residual_Stacked
```

## Ablation

Run the residual model with and without the hourly baseline as an explicit residual feature:

```powershell
.venv\Scripts\python -m intraday_power_quant.cli --config configs/jakob-local.json ablation --output-dir outputs/ablation
```

Current ablation result from the completed local run:

```text
With hourly baseline feature     MAE 17.0951  RMSE 24.6850  R2 0.4911
Without hourly baseline feature  MAE 17.0965  RMSE 23.9013  R2 0.5229
```

## Portfolio Positioning

Suggested title:

> Intraday Power Market Quant Engine: Transfer Learning for 15-Minute DK1 Price Forecasting and Flexibility Valuation

Suggested claim:

> I converted an hourly electricity-price forecaster into a 15-minute forecasting and trading-research engine using transfer learning, residual correction, ensemble models, realistic validation, and a flexibility simulator.

## Walk-forward forecast history

The website's backtests run on **walk-forward out-of-sample forecasts** for 13 November 2025 to 4 March 2026 (10,744 quarter-hours in 8 blocks of 14 days), instead of a single 22-day test split. Before each block, the 15-minute residual and direct ensembles are retrained on all 15-minute data strictly earlier than the block (expanding window, first block after 35 days); the hourly source model is trained once on hourly data before 1 October 2025. No interval is predicted by a model that saw it.

```powershell
pip install -e ".[training]"
python scripts/repair_demand.py
python scripts/collect_stages.py
python scripts/build_in_time_data.py
python -m intraday_power_quant.cli walk-forward --data-dir data/in_time --output-dir outputs/walk_forward
python scripts/export_walk_forward.py
python scripts/enrich_deployment_features.py
python scripts/build_price_ranges.py
python scripts/import_imbalance_prices.py --from-api
python scripts/export_formula_features.py data/in_time/final_15min_day_ahead_safe_modeling_dataset.csv
python scripts/build_saved_comparisons.py
python scripts/build_range_trading.py
python scripts/build_story.py
```

`data/raw` needs the thesis modeling datasets with ISO timestamps (the thesis CSVs are day-first, `dd-mm-yy HH:MM`).

### Demand correction (22 December 2026)

In the 15-minute dataset, demand ran ahead of time: hours that repeat the one before were missing, so every later value landed too early. The day-ahead demand forecast lost 15 hours between October and March and the actual demand 4 hours at the clock change on 26 October. `scripts/repair_demand.py` finds the gaps by comparing daily shapes with correctly timed series (Energy-Charts' forecast for all of Denmark, CC BY 4.0, and settled DK1 consumption) and writes a corrected copy to `data/processed`; the original is unchanged. On older, correctly timed data with 16 hours removed at random, it put 95% to 99% of hours back in the right place. The correction is an estimate until the columns are downloaded again from ENTSO-E.

All forecasts were retrained on the corrected data. The main forecast's MAE went from 18.48 to 18.02 EUR/MWh (95% interval for the change -1.4 to 0.2, so not a clear gain). The hourly training data before October 2025 is not affected. (These scores still used wind and sun forecasts that came out too late, see below.) The SARIMAX, LSTM and CNN-LSTM rows come from the thesis and were not rerun.

### Only what was known before the auction (23 December 2026)

The day-ahead auction closes at 12:00. Energinet's day-ahead wind, sun and total production forecasts come out at 18:00, and some "24 hours earlier" measurements had not happened yet for the afternoon hours. `scripts/build_in_time_data.py` writes a copy of the modeling data to `data/in_time` without them:

* **Wind and sun** come from the project's own models, trained every month on earlier data, from weather forecasts issued two days ahead (Open-Meteo). Before May 2024 the official forecasts remain, for learning only; no test interval uses them. The trading rules use the same forecasts.
* **Expected total production** is dropped.
* **Measurements** from 11:00 onwards the day before are replaced by those one day older, and gas prices by the day before that. Measured wind and demand come from settled data, which in practice is published later than the real-time readings a bidder would use.

These choices were fixed before the retraining was run. The main forecast's MAE went from 18.02 to 20.16 EUR/MWh (95% interval for the change 0.95 to 3.54). The SARIMAX, LSTM and CNN-LSTM rows come from the thesis and still use the late forecasts.

### The real CatBoost (23 December 2026)

The scores above were made with a stand-in: `six`, a package CatBoost needs, was missing on the computer that trained the models, and the code then quietly used scikit-learn's ExtraTrees instead. This was found on 23 December 2026. A package that is installed but cannot be loaded is now an error. With CatBoost, and nothing else changed, the main forecast's MAE went from 20.16 to 19.84 EUR/MWh (95% interval for the change -0.96 to 0.32, so not a clear gain). The models that contain neither CatBoost nor the hourly source model gave identical results. All numbers below are from the new run.

### Choosing the forecast without hindsight

The website's `Prediction` series is the **walk-forward champion**, chosen per block with two rules that only use information available before the block:

* **Nested selection:** the candidate (hourly baseline, TL residual average, TL residual stacking, direct 15-minute) with the lowest MAE on all *earlier* blocks' out-of-sample forecasts; the first block uses the configured champion.
* **Training-CV gate:** a model trained on 15-minute data may only be champion if its time-series cross-validated MAE on that block's *training* data beats the hourly baseline's; otherwise the block falls back to the baseline.

Result: the hourly baseline is champion in 7 of 8 blocks and TL pure stacking in block 5, which gives an MAE of 19.84 EUR/MWh. Looking back, TL pure stacking alone would have been best (18.78), ahead of the hourly baseline (20.00), the TL average (20.71) and the direct 15-minute ensemble (21.67), but that was not known beforehand, so it is not the main forecast. A **candidate rule**, the same gate measured on the last 2 CV folds only, is evaluated alongside without being adopted. It picks TL pure stacking in block 8 only and scores 19.90, level with the official rule. With ExtraTrees in place of CatBoost it had looked better (18.82 against 20.16), which did not hold, so it stays a candidate. Its per-block decisions are recorded (`Candidate_Champion` in `walk_forward_blocks.csv`, `candidate_champions` in the deployment manifest). The ungated transfer forecast remains available as `Transfer_Residual_Prediction`. Per-block champions, gate errors and train-CV vs test errors are written to `outputs/walk_forward/walk_forward_blocks.csv`.

### Price range

`src/intraday_power_quant/price_range.py` puts a range around the main forecast: the forecast plus the spread of its own earlier errors within two hours of the same time of day, where an error 21 days old counts half as much as yesterday's. Day D only uses errors from days before D, all of which are published before D's auction closes. The first 21 days have no range. `python scripts/build_price_ranges.py` writes `deployment_data/price_ranges.csv.gz` and `price_range_check.json`; run it whenever the forecasts change. `GET /api/price-range?days=40` returns the low (10%), middle and high (90%) price in DKK/MWh with the check.

On 91 unseen days the 80% range held 80.9% of prices (95% interval 77% to 85%, resampling whole days). It is slightly too narrow on calm days (78%) and too wide on windy days (84%). The same recipe around "tomorrow repeats today" needs a range 40% wider. The recipe's settings were picked after comparing 13 variants on these same days; their scores were close (this was before the demand correction below; the recipe was kept unchanged), but the check is not fully independent of that choice. The range is only for the main forecast, and it does not foresee rare price spikes.

### Risk before the day

`src/intraday_power_quant/forecast_risk.py` sets a limit before each day that a rule's result should fall below 1 day in 10 (and 1 in 20), with the average result beyond it (value at risk and expected shortfall). The rules decide from forecasts, so the day's plan is known before its prices are. Two methods are compared, both on earlier days only:

* **Forecast:** what the forecast says the plan will make, plus how far the rule's earlier days ended from that, scaled by plan size.
* **Past prices:** today's plan at the prices of each earlier day (historical simulation, the usual method).

Adding the price range's errors directly to the plan was tried first and rejected: rules that buy the cheapest forecast hours pick the hours where the forecast is most wrong, and results fell past the 1 in 10 limit on 17% of trader days. With the forecast method above it is 8% to 9% for the trader and battery rules, and 5% for the 1 in 20 limit. Scored on how well the limits fit (quantile loss, about 90 days), it beats past prices by 13% to 18% for the battery rules but is about 30% worse for the trader rules, which only depend on price changes within the day. Rules with fewer than 15 checked days show no limits.

`POST /api/custom-strategy/risk` takes the same request as `/api/custom-strategy` and always checks the whole history, without the daily loss limit. The front page shows it under *How much could it lose in a day?*

### Trading with the range

`scripts/build_range_trading.py` tests on the 91 days with a range whether the range improves trading (`public/data/range-trading.json`, shown on the benchmarks page):

* **Battery plan:** the best plan for the day at the middle price, moved a set share towards the bad end of the range. At 25% it earned 659,953 DKK against 736,457 for the plain forecast, and losing days fell from 42% to 19%. The 95% interval for the profit difference is -214,000 to 49,000 DKK, so only the lower risk is clear. All four levels are shown; without extra caution it earned most (758,485), but with 38% losing days. A few other ways to use the range were tried on these days with the earlier forecast, and gave similar results.
* **Fixed rules:** skip a trade when the day's average price lies inside the 80% range. For the trader no rule clearly earned more and 8 of 12 clearly earned less. For the battery, 2 of 10 clearly earned more. Trading smaller instead of skipping (trader only) did not help either.

`GET /api/forecast.csv` returns the forecast, its range and the actual price for use in another model.

### Access for programs and AI agents

* `GET /api/forecast?day=YYYY-MM-DD&resolution=hour|quarter`, `GET /api/risk?rule=…&trade_as=trader|battery` and `GET /api/accuracy` return JSON. The full description is at `/api/openapi.json`.
* `POST /api/assistant` is a read-only MCP server with the same three answers as tools (`src/intraday_power_quant/mcp_server.py`). It supports the 2026-07-28 revision and the earlier ones back to 2025-03-26, without sessions or streaming.
* Every answer has `answered_at` and `forecast.version`, a fingerprint of the forecast files, plus the days covered. The forecast is historical until the daily run exists (step 5 in `CHECKLIST.md`).
* The limit is 60 requests a minute per address. It is counted per running server instance, so it discourages heavy use but is not a hard guarantee.

### The front page's map and layers

`scripts/build_story.py` builds `public/data/story.json`: the dotted map (region outlines and wind turbines from OpenStreetMap, and the places whose weather the wind and sun models read) and one ordinary forecast day, chosen because its average error is closest to the usual one. `GET /api/power-now` returns Energinet's latest five-minute reading for DK1, kept for a minute: production, the flow on each cable, and demand as production plus net import.

`GET /api/price-today` explains the day's price in a few sentences (`src/intraday_power_quant/price_today.py`): the average against the past 30 days, the wind forecast against its usual level, Germany's price, and the cheapest and most expensive hour. Wind is only named as the likely reason when its forecast was more than 25% from usual and the price moved the other way, which was the case on 85% of such days from 30 August to 23 December 2026. If the data is missing or not from today, the page shows its general text instead.

### Outages

Companies must publish outages of cables and power plants as market messages, free from Nord Pool. `scripts/collect_outages.py` downloads every version for DK1, and `src/intraday_power_quant/outages.py` rebuilds what was known at 11:30 the day before each delivery day, counting each unit once. `GET /api/outages` lists what is out of service now.

`scripts/build_outage_test.py` checks whether this helps an hourly LightGBM model, retrained each year on earlier years (1,649 days, 2021 to 29 September 2025; `public/data/outage-test.json`). Average error changed by -0.20 EUR/MWh (95% interval -0.43 to 0.02), and by -0.12 with the outages of random other days. New cable outages of 500 MW or more did not move prices measurably against the forecast. Outages are therefore not a model input. The 15-minute model itself was not retrained with them.

### If a cable or power plant fails

`public/blackouts.html` shows what an unexpected failure in Denmark does to prices, to the flow-based market, and what a blackout costs.

```
python scripts/collect_blackouts.py   # Nord Pool, Energinet and JAO, no key, about 15 minutes
python scripts/build_blackouts.py     # writes public/data/blackouts.json, about a minute
```

The numbers are not updated by a daily job; run the two scripts to refresh them. The method is in `src/intraday_power_quant/blackouts.py`:

* **The same day.** Unplanned outage messages are matched to sudden, lasting falls in Energinet's five-minute readings, and only kept when the message came out after the fall. That gives 44 failures from March 2025 to December 2026. In the 32 where Denmark lost power, the balancing price was 264 EUR/MWh above the auction price for two hours (95% interval 155 to 390, middle case 149), about 1 EUR/MWh for each megawatt lost. By the third hour it was back to normal. The largest loss was 631 MW, so anything beyond that is a guess. In the 12 where a way out was lost it was 46 below (-87 to 12).
* **The days after.** The auction price is regressed on changes from the day before in wind and sun, demand and cable limits, 2023 to 2026, once with the neighbours' prices held still (too low) and once without (too high). The page uses the middle: 1,000 MW less production adds 11 EUR/MWh in the west and 27 in the east, and 1,000 MW less import by cable 7 and 12. Since the flow-based market started, the effect of cables in the west cannot be told from zero (2.0, interval -5.4 to 14.1).
* **The flow-based market.** The largest import and export that fit within JAO's published limits, with and without each cable, for all 64 combinations of six connections. With every cable in place it is within 1 MW of what JAO publishes in all 184 hours checked. Viking Link has its own auction and the lines across Øresund are part of a shared grid, so neither can be taken out here.
* **A blackout.** Average demand times hours times 174 DKK/kWh, the Danish Energy Agency's estimate from March 2023.

The test under *Outages* above found no effect because it did not look at which way the power flowed.

### A model for every stage

`python scripts/collect_stages.py` collects hourly production, demand and cable flows (Energinet), Norway's reservoirs (NVE), Denmark's gas stores, and weather forecasts as issued two days ahead (Open-Meteo's archive, from February 2024). `python scripts/build_stage_test.py` then trains a model for each stage on earlier data only, adds its forecasts to an hourly price model, and writes `public/data/stage-test.json`. `src/intraday_power_quant/stages.py` holds the rules for what was public at 11:30 the day before.

This test is what led to the main forecast's change to inputs known in time, described above.

Hourly test, 428 days from July 2024 to September 2025, average price error in EUR/MWh:

| The price model knows | Error | Change (95% interval) |
| --- | --- | --- |
| No forecast of wind or sun | 27.41 | |
| Own wind and sun forecasts, from weather issued two days ahead | 20.66 | -6.75 (-8.24 to -5.33) |
| Official wind and sun forecasts, too late to use | 20.81 | +0.14 (-0.38 to 0.73) |
| Own, plus cable flows | 21.01 | +0.35 (0.04 to 0.64) |
| Own, plus demand | 20.67 | +0.01 (-0.23 to 0.21) |
| Own, plus reservoirs and gas | 21.02 | +0.35 (-0.03 to 0.76) |
| Own, plus all three | 20.97 | +0.31 (-0.03 to 0.71) |
| Own, plus all three from random other days | 20.66 | 0.00 (-0.27 to 0.25) |

The first change is against no forecast, the others against the own forecasts. Only wind and sun are worth keeping. The official wind forecast is still the more accurate one (324 MW off with its usual error removed, against 370), but the price model does equally well with the earlier one. On the 15-minute forecast the change did cost accuracy (18.02 to 20.16, before CatBoost was restored).

### A forecast every day

`.github/workflows/daily.yml` is planned on GitHub for 23:17, 01:17, 03:17, 05:17 and 08:17 UTC, and once more at 12:43 UTC when the real prices are out. GitHub has started it about 7.5 hours late, so the first try is just after midnight in Denmark, more than 10 hours before the auction closes at 12:00. Once a forecast is saved, later tries leave it as it is. Nobody's own computer has to be on. It starts with these steps:

```
python scripts/collect_daily.py    # prices, gas, reservoirs, measured wind and sun, weather forecasts (free, no key)
python scripts/run_daily.py        # forecast tomorrow, save it, score the earlier ones
python scripts/build_daily_test.py # not in the job: the test on past days that gives the numbers below
```

The thesis model needs inputs that are not free every morning, so this is a lighter one (`src/intraday_power_quant/daily.py`). The average of XGBoost, LightGBM and CatBoost learns the price of each hour from hourly prices since May 2024, and a small LightGBM model learns how the quarters differ from their hour since October 2025. Inputs are recent prices in DK1, Germany, southern Norway and Stockholm's area, the project's own wind and sun forecasts, weather forecasts issued two days before, gas prices three days old, Norwegian reservoirs and the calendar.

Choices were made on January to June 2026. The days from 1 July to 22 December 2026 were scored once, afterwards: it was off by 27.2 EUR/MWh on average over 175 days, against 43.3 for repeating the day before, when the price averaged 161.5. The range that should hold 80% of prices held 75%. In the test the model was trained every 14 days; the job trains every morning.

Each forecast is one file in `public/data/daily`, with the time it was ready. The job refuses to publish if an earlier file has changed, and a forecast that is not ready by 12:00 is not published. If inputs are missing or too old, there is no forecast that day, and the front page says why. `score.json` holds the running score.

### Morning note and paper trading

`public/morning.html` is written by the daily job, after the forecast and also before 12:00.

```
python scripts/build_paper.py         # tomorrow's orders, and what earlier ones earned
python scripts/build_strategy_history.py  # every strategy since January, by month and kind of market; needs collect_outages.py 2024
python scripts/build_note.py          # reasons for tomorrow's price, and for the last miss
python scripts/build_options.py       # value and trade five options on tomorrow's prices
python scripts/change_strategy.py "Night long, evening short" "why"  # follow another strategy from the next open day
python scripts/build_paper.py replay  # done once: 24 October to 24 December 2026
python scripts/build_note.py test     # done once: how much of the misses come from wind and sun
```

**Paper trading** (`paper.py`). The five rules in the lab's book trade a battery of 100 MWh and 25 MW in the day-ahead auction, with the lab's fees and 85% round-trip efficiency. The battery setup is used because all its trades could have been made: orders depend only on the forecast and on what is in the battery, and they take the auction's price. The other setups close trades at prices nobody could have traded at, or in the imbalance market. The book nets the five rules and shares one battery. The rules' limits come from prices up to March 2026 and the model's choices from prices up to June, so the paper trades from 24 October to 24 December (`replay.json`) use days neither had seen, but they are still calculated afterwards. The page counts from 1 January 2026, with the earlier days worked out in the same way; the model's choices were made on January to June, so those months are a weaker test. Its graph begins on 1 November, at what each line had reached by then. Started on 1 July instead, the first five rules end at 3.9 million DKK. The battery lost 10% of the energy until late December 2026 and 15% since. The replay was worked out again with 15%, while the live orders made before the change stand as they were; newer order files state their `efficiency`. From 25 December 2026 each day's orders are saved in `public/data/paper` before the auction, and the job refuses to publish if an earlier file has changed. A day without orders earns nothing. The battery that trades follows one strategy at a time: the five in the book together, any one of the lab's 18 rules, or "Best plan plus reserves". "Residual demand" uses the project's wind and sun forecasts and the consumption three and four weeks earlier, "Wind fade" the wind forecast, and "Below the hourly baseline" compares each quarter-hour with the daily model's average for that hour. The two rules with several sizes use full power only at the extremes. One of the five can also be swapped for another rule: `rules` in `strategy.json` and in the order files say which five trade together. The saved "All five" stays the first five, so old days compare, and the newest five are worked out afterwards for the days before the swap. A change marked `earlier` in `strategy.json` is also what the days before 25 December are shown with, since those are worked out afterwards anyway; the live days always count as their saved orders say. The "Change strategy" workflow in GitHub Actions makes both kinds of change, which needs write access to the repository. The change starts on the first day without orders whose auction is still open, keeps the energy in the battery, and is added to `strategy.json` with its reason; the page shows that log. Orders for the book and its five rules are still saved each day. The other rules are worked out afterwards for the comparison. `lab.json` holds what every ready-made rule in the lab has made up to now on the daily model's forecasts, for the note under the lab's result; the trader's part stops at the last day whose final imbalance price is out. `history.json` holds every strategy's daily profit since 1 January 2026 and what the market was like (`market_days.py`): price level, swings, spikes, negative prices, and outages from Nord Pool's messages. The page shows it under "Choosing a strategy". `market.json` (`scripts/build_market.py`) holds what to beat: the battery's price, from Ember's estimate, and the S&P 500 with dividends, from Shiller's figures. The page turns each strategy's profit into a yearly return on that price, after running costs and fading. Wear on the battery, its effect on the price and outages are not counted.

**Six rules added on 28 December 2026.** They were chosen from about 100 versions tried on the daily model's forecasts. "Best plan for the forecast" is the optimisation that studies of battery trading compare rules with ([Probabilistic forecasting for day-ahead prices and battery trading](https://arxiv.org/abs/2604.19580)); it reuses `plan_battery_day` and has no limits to choose. "Two rounds a day" follows [Hou and Bunn](https://lbsresearch.london.edu/id/eprint/3817/), who found at most two trades a day the most robust; its 120 DKK is about half of what fees and lost energy cost for one round. "200 DKK from the day's average" and "Fixed prices" skip trades too small to pay for themselves, as in [Abramova and Bunn](https://arxiv.org/abs/2108.13511). "Dips and peaks" compares with a moving average, and "Midday long, evening short" with the clock, for the hours with sun. Limits were set on January to June 2026. The choice of which six to keep was made after seeing all of 2026, so their results are somewhat flattering. Rules that buy when wind and sun are strong compared with demand were tried and left out, because they earned almost nothing.

**Best plan plus reserves** (`reserves.py`), added on 28 December 2026. The same optimisation as "Best plan for the forecast", but in each four-hour block it may hold 10 of the 25 MW ready for one of two reserves that Energinet pays for: FCR (`FcrDK1`) or upward mFRR capacity (`mFRRCapacityMarket`). The choice uses the price forecast and the reserve prices of the day before; the pay is the price set for the day itself. FCR keeps 12.5 MW and half an hour of energy free both ways, mFRR keeps 10 MW and two hours of energy for selling. The energy is planned in steps of 0.8 MWh, which costs about 1%. From 1 January to 27 December 2026 it makes 28.2 million DKK, against 20.9 for Best plan, and 12.5 of it is pay for reserves. With half that pay the same plan makes 21.9. It assumes that every bid is accepted without moving the price and leaves out activations, and it was chosen after seeing the whole year. FCR closes at 08:00 and mFRR at 07:30 the day before, so when the battery follows it, the job only offers what is still open. The order file then has `reserves`, what each block is kept ready for. In the lab and the benchmarks it is one of the rules when the battery stands in as a reserve. It cannot be one of the five.

**Standing in as a reserve next to any strategy** (`stand_ready` in `reserves.py`), added on 29 December 2026. The trades stay exactly as the strategy makes them. In each whole block of four hours, Danish time, the battery offers 10 MW (at most 40% of its power) if the trades leave the power and energy above free in all of the block. If both reserves fit, it offers the one that paid most in the same block the day before, and it is paid the price set for the day itself. As above, every bid is assumed accepted, none moves the price, and activations are left out, so real pay would be lower. The lab, "Combine strategies" (mirrored in `strategy-lab.js`) and the benchmarks have a checkbox for it, on by default for the battery, and use `deployment_data/reserve_prices.csv.gz` from `scripts/import_reserve_prices.py`. The morning note switches between trading only and with reserves; `summary.json`, `lab.json`, `history.json` and `market.json` hold the second set under `with_reserves`. A change in `strategy.json` with `reserves` turns it on for the live battery, here from 31 December 2026. Its offers are then saved in the order file with the orders, only for reserves whose auctions are still open. Live days before that have no reserve pay. A trader has nothing to stand ready with, so the choice is hidden there.

**Options** (`options.py`, `scripts/build_options.py`). Five options on tomorrow's hourly prices: a cap, a floor, a straddle, and the price gap to Germany in each direction, which is what a transmission right on that border pays. The value is the average payment over the forecast plus its own misses of the last 60 days at about the same time of day. The gap is forecast by the daily model with the gap as its target (`deployment_data/gap_test.csv.gz` for past days). Free market prices for such options do not exist, so the other side is a made-up seller with the same method and yesterday's prices as its forecast, and every trade costs 5%. The rules were committed before any result was seen. That seller overcharges, so the page compares with selling every day: the model adds to that for the cap, floor and straddle, but not for the cable to Germany.

**Reasons** (`note.py`). For tomorrow, the model is asked again with one thing as it is today: the wind in Denmark, the wind abroad, the sun, the temperature, the gas price or the day of the week. The difference is that change's effect, and "Other" is the rest. (Splitting the forecast with SHAP values was tried first. It blamed wind on days when the wind had not changed, because the model uses the change in wind together with the last price.) For a miss, the model is asked again with Energinet's day-ahead forecast of wind and sun, put on the project's own level over the 90 days before. The auction prices what was expected, so that is a fairer comparison than the weather that came.

### Side project: oil stocks from space

`public/oil.html` estimates the crude oil stored at Cushing, Oklahoma, from shadows inside 355 tanks with floating roofs. `scripts/build_oil_storage.py` collects the data (no keys needed) and `src/intraday_power_quant/oil_storage.py` holds the method.

The page updates itself: `.github/workflows/oil.yml` runs `python scripts/build_oil_storage.py --update` every day at 17:43 UTC and commits `public/data/oil-storage.json` when there is a new clear image or official figure, which also deploys the site. Images appear about two days after a satellite pass (every two to five days) and cloudy ones are skipped. Published estimates are never changed; `live` in the file lists those made by the daily job, with the day each was made. The update stops without publishing if data is missing or the numbers make no sense. If the US statistics site refuses, the last official figures are kept.

* **Data:** 269 almost cloud-free Sentinel-2 images since 2018 (10 m pixels) at the first build, more since, tank outlines from OpenStreetMap, weekly stocks from the US Energy Information Administration.
* **Method:** line up each image, cut out each tank with the sun on the same side, compare the shaded with the lit side of the roof, divide by the sun's angle, then a ridge regression to the total. Measurements from before a tank was built are left out.
* **Score:** each of the 185 images since 2021 is estimated using only stock figures published before it. Average miss 2.3 million barrels, correlation 0.90. The last published figure misses by 1.2, so the images do not beat it, and adding them to it did not help. A figure from a year earlier misses by 8.4. If learning stops after 2022, the miss on later images is 3.5.
* **Choices:** the shadow measure and penalty were chosen on 2018 to 2022, but first results for later years had already been seen by then.

The same page follows the crude oil tanks at Kalundborg refinery in Denmark. `scripts/build_kalundborg.py` (needs `rasterio` and `scipy`) measures the shadows in seven tanks and reads which large tankers lie at the jetty from the Danish Maritime Authority's position files. There are no official figures to learn from, so the roof's depth comes from the sun and the shadow alone (`src/intraday_power_quant/refinery_tanks.py`), and the test is whether the tanks fill after a tanker has been in. The oil job runs it every day.

### Energy ships

`public/ships.html` follows tankers. The live map comes from `GET /api/ships` (`src/intraday_power_quant/ships_now.py`): ships that report type 80 to 89 and were heard in the last hour by stations on the Finnish coast (Fintraffic / digitraffic.fi, CC BY 4.0). `scripts/build_ships.py` writes `public/data/straits.json`, weekly averages of the IMF PortWatch estimates of tankers a day through ten straits since 2019. `.github/workflows/ships.yml` runs it every Wednesday. It fetches the last 14 months and keeps the older weeks. `--map` rebuilds the dotted maps from Natural Earth.

The page also tells how one full tanker, the Eneos Endeavor, crossed the Strait of Hormuz without its signal in May 2026. There are no free ship positions from there, so the facts come from the news reports linked on the page. `scripts/build_hormuz_tanker.py` makes the satellite photo of the waters where the signal stopped, and the map. It is run by hand and needs `rasterio`, `scipy` and `pillow`. The photo shows ships of that size, not which one it is.

The counts miss ships that switch their signal off. In the Strait of Hormuz since March 2026 that makes them far too low, and the page says so. PortWatch data is under the IMF's terms: name the source, and ask the IMF before any commercial use.

### Reservoirs and gas stores

`public/reservoirs.html` shows how much energy is stored in Norway's reservoirs and mountains (NVE) and Denmark's two gas stores (Energinet) against earlier years, and forecasts the reservoirs one to eight weeks ahead.

The forecast (`src/intraday_power_quant/reservoirs.py`) is the usual change for the time of year, corrected for what is unusual that week: snow, rain and melting, runoff, temperature, the level and last week's change. NVE publishes the level of a week that ended on Sunday on the Wednesday after, so the weather until that Wednesday morning is known. Snow and weather come from NVE's snow model at 34 places by the hydropower lakes (`norway_weather.py`). How much each counts is learned with ridge regression on earlier years at about the same time of year. The settings were chosen on 2010 to 2017, and 2018 to 2026 was scored once:

| Weeks ahead | Forecast, TWh off | Without snow and weather | Usual change | Inside the 80% range |
| --- | --- | --- | --- | --- |
| 1 | 0.58 | 0.90 | 1.05 | 77% |
| 2 | 1.33 | 1.69 | 1.85 | 76% |
| 4 | 2.46 | 2.89 | 3.01 | 75% |
| 8 | 3.79 | 4.42 | 4.49 | 77% |

One week ahead it was better than the version without snow and weather in every year. In 2022, when prices were extreme, it was worse from two weeks ahead and on.

The live forecast also uses the weather forecast for the five days after the Wednesday (Open-Meteo's archive of ECMWF forecasts, CC BY 4.0). `data/norway_weather_forecasts.csv` holds the ones issued before each Wednesday since February 2024. The model learns from how the weather turned out and is used with the forecast, whose usual error is corrected from finished weeks. The rule set before the test was: a certain gain one week ahead, and no loss at two, four or eight. It passed, on every week since August 2024:

| Weeks ahead | With weather forecasts, TWh off | Without | Usual change | Inside the 80% range |
| --- | --- | --- | --- | --- |
| 1 | 0.46 | 0.55 | 0.98 | 87% |
| 2 | 1.02 | 1.20 | 1.68 | 82% |
| 4 | 1.95 | 2.07 | 2.59 | 82% |
| 8 | 2.95 | 2.99 | 3.84 | 91% |

One week ahead the gain was 0.03 to 0.14 TWh (95% interval). At eight weeks it could be chance. If a week's weather forecast cannot be fetched, the forecast is made without it and the page says so. The snow and weather figures are the ones stored today, which may have been corrected since they first came out, so the live forecast could do slightly worse.

Satellite images were tested too and left out. NOAA's daily snow maps (IMS, from satellites, 24 km since 1997 and 4 km since 2004) were read around the same 34 places each Wednesday, and used to correct the forecast in five ways: snow cover, its change, its gap to the snow model, both together, and snow the model has where the satellite sees none. The best way on 2010 to 2017, chosen before looking further, changed the average miss on 2018 to 2026 by -0.04% (95% interval -0.8% to 0.8%), so there was nothing to gain. The maps agree well with NVE's snow model (correlation 0.96), and they show where snow lies but not how much water it holds.

`python scripts/collect_norway_weather.py` adds new weather forecasts and `python scripts/build_reservoirs.py` writes `public/data/reservoirs.json`. `.github/workflows/reservoirs.yml` runs it every Wednesday after NVE publishes, and again on Thursday.

### Why the front page and the benchmarks differ

The same fixed rule gives the same result on both when the settings match (`tests/test_forecast_risk.py` checks this). By default only the period differs: the front page covers the last 30 days and the benchmarks the last 20. Neither uses a daily loss limit; both let you set one.

### Benchmark tuning

The benchmark dashboard tunes strategies **walk-forward**: before each 10-day test block, every strategy picks the parameter setting with the best *neighbour-smoothed* P&L over the 20 days before the block (the setting averaged with its adjacent grid settings, so a stable region beats a lone peak) and trades it unchanged on the block. One sweep over the window records each setting's daily P&L, so no fold re-simulates. **OOS kept** reports out-of-sample P&L per day as a share of tuned P&L per day. The default window is the last 40 days (2 blocks). The optimizer loops were moved from per-row pandas indexing to NumPy arrays (identical results, about 9x faster for Prop), and a bug where Prop requests converted the cached price frame to DKK for later battery requests was fixed.

The Strategy Lab defaults to the final 30 complete days and can test the whole history.

The comparison also includes the **Strategy Lab's ready-made strategies** (tagged *Lab*; `src/intraday_power_quant/lab_presets.py`). They are read from `public/strategy-presets.json`, the same file the lab page loads, so both always test the same rules. Signals are built as in the lab (DKK forecasts and thresholds; presets without their own forecast use the dashboard's forecast selector), and the trades are settled with the benchmark's setup, prices and costs: Prop proxy, unclosed imbalance positions, or the battery. Each preset runs over the whole window, so lagged signals and the battery's state of charge carry over, and is scored on the same days as the tuned strategies. Presets are fixed rules and never tuned, so they have no tuned P&L or test grid; their thresholds were set when the lab was built from the same price history, so they are not strictly out of sample either. Dynamic-sizing presets run in the Prop setup only.

## Website

The site is written for someone arriving from a CV. The front page (`public/index.html`) has four parts: who built it and why (with the film), three findings, one strategy test, and expandable rows for everything else. `/benchmarks.html` shows a ranking, the selected strategy, and the same kind of expandable rows. Rows only do their calculations while open.

Visible wording is plain: *Trader* is the Prop proxy setup, *Battery owner* the battery setup, and *Is it skill or luck?* the robustness and significance checks described below. The style is deliberately simple: `public/site.css` holds a dark page with light text, one blue, green for buying and red for selling, system fonts with Geist for headings (`public/fonts`, SIL Open Font License), and thin lines between parts. Chart and film colours are set in `strategy-lab.js`, `benchmarks.html` and `intro-film.js`. Planned work is in [CHECKLIST.md](CHECKLIST.md). The three findings are typed into the page (forecast error 19.8 against 25.2 EUR/MWh for repeating the same time yesterday, the best ensemble level with SARIMAX, the clock-only rule ahead on 92 of 112 days), so update them when the data changes.

## Introduction film

The front page opens on a wind farm at sea drawn in text characters (`public/opening.js`). The blades turn faster when Energinet's live reading shows more wind power. The scene stands still for visitors who prefer reduced motion, and stops when off screen.

Below it is a 64-second animated introduction (`public/intro-film.js`, `public/intro-film.css`): gather, clean, model, train, validate, trade. The train chapter shows how the four model families (tree ensembles, SARIMAX, LSTM, CNN-LSTM) were each trained two ways: directly on 15-minute data, and with transfer learning from a model trained first on the hourly history, neural networks included. It is drawn on a canvas as a pure function of time rather than shipped as a video file, so it stays sharp at any size, weighs a few kilobytes and can be edited as code. It has chapter buttons, and a caption per chapter that says the same in words; the Model and Train chapters state the central idea outright: patterns are learnt on the hourly market and adapted to the 15-minute market; it starts by itself when it comes on screen, waits while it is off screen, and starts over when the visitor comes back to a finished film. There are no play or pause buttons. Visitors who prefer reduced motion get a finished frame. The figures in it (47,066 hourly rows, 14,108 quarter-hours, 75 inputs, 8 walk-forward blocks, the model errors) are typed into the script, so update them there when the data or models change.

The benchmark dashboard opens in the trading setup last used in the Strategy Lab (Prop proxy or battery): the lab stores the choice on the device and adds `?setup=` to its benchmark links.

## Strategy Lab

The Strategy Lab is on the landing page (`/#lab`; the old `/strategy-lab.html` redirects there) and opens on the battery owner with the cheapest and priciest 20%, because a battery's trades can be placed in the auction while the trader closes at prices nobody could have traded at; the robustness card names the run it tests (rule, setup and period), and the benchmark dashboard lives at `/benchmarks.html`. Press one of 18 ready-made strategies (19 for a battery that also stands in as a reserve), such as long the day's cheapest 20% of forecast intervals and short the priciest 20% (optionally sized up in the extreme 5%), or backtest your own threshold rules against the saved DK1 data. Write a formula (including the per-delivery-day inputs `forecast_rank`, `forecast_z`, `forecast_spread`, `forecast_mean`, `forecast_nearby`, `half_day_rank`, `best_plan` and `hour`), or choose a forecast price, forecast-minus-baseline spread, forecast change, or uploaded CSV signal. Set lower/upper thresholds and direction, optionally with dynamic sizing (step or scaled up to a maximum multiplier at outer thresholds), then choose physical battery or the long/short Prop proxy. Prices, fees and cashflows in this lab use DKK.

The **Portfolio** panel combines the runs you have made (up to five) into one book. Positions are added up per 15-minute interval with equal, inverse-volatility or manual weights, so opposite trades cancel before costs, and the book is re-simulated with the same Prop proxy rules (next day-ahead move, imbalance close at day end, cost on every MWh change). It reports netted P&L against the sum of stand-alone runs, the trading cost saved by netting, drawdown and net exposure for the chart window, an optional net-exposure cap and portfolio daily loss limit, and an hourly P&L correlation matrix with a diversification ratio. Volatility, correlation and diversification use the whole test period (in-sample), so treat them as illustrative. Below it, **book robustness** (`POST /api/portfolio/robustness`) re-simulates the netted book on the server with the same rules and reports the book's earlier-vs-test performance and significance tests; it updates automatically whenever runs are ticked in or out or the weights, cap or loss limit change. Running the same rule twice replaces the earlier copy, so a strategy is never counted twice in the book, and the multiple-testing adjustment counts distinct rules. When the panel comes into view it fills the book with five starter strategies (cheapest/priciest 20%, forecast momentum, night/evening, daily z-score reversion, power vs gas); each row has a picker to swap that slot for any preset, which re-runs only that slot without changing the replay. A toggle at the top of the lab switches the backtests between the Prop proxy (default) and the physical battery; switching starts a fresh comparison, dynamic sizing is Prop-only, and battery runs show charge/discharge and state of charge.

**Rolling performance weights** (`rolling_weights` in `src/intraday_power_quant/portfolio.py`, mirrored in the browser) are a fourth weighting option next to equal, inverse-volatility and manual. Each day's weights come only from the runs' stand-alone P&L over the previous window (5, 10 or 20 days): a run's share of the window's profit, with losses counted as zero, scaled so the weights sum to the number of runs. A tilt (0-100%) moves the weights from equal towards that share, and a cap (default 2x) stops the book going all-in, handing the excess to the uncapped runs. The first window of days, and windows where no run made money, use equal weights. The panel shows the weights over time, the weight at the replay time, and the equal-weight book as a comparison line and figure; book robustness reports the equal-weight result for both periods too. The rule adds to recent winners and cuts recent losers: on the starter book it roughly doubled P&L over 92 days, but almost entirely by concentrating in Forecast momentum, which won throughout that period, and the preset thresholds were chosen on the same history. It helps while winners persist and hurts when leadership rotates, so read it against the equal-weight book.

Every new run replays by itself once the lab is on screen. There are no play or pause buttons: Skip to the end or the position bar stops the replay. Visitors who prefer reduced motion get the finished test. The replay chart advances continuously while playing: the chart is redrawn every animation frame from a fractional replay position, with the newest point interpolated and the axes easing to new ranges, while the result panels update a few times a second.

With the battery setup the book is **one shared battery** (`simulate_battery_book` in `src/intraday_power_quant/portfolio.py`, mirrored in the browser). Each interval the runs' weighted dispatch requests are added up (charging negative, discharging positive), opposite requests cancel, and the battery executes the net request within its power and state-of-charge limits, using the first included run's battery settings. The cap becomes a power cap in MW, and the daily loss limit idles the battery for the rest of the (UTC) day while it keeps its charge. The sum of stand-alone runs assumes one battery per run, so the shared book usually moves far less energy: the fee figure shows fees avoided by sharing one battery, which is netting plus energy one battery could not deliver. A book combines runs of one setup only. Battery significance is the daily t-test only: the day-shuffle and timing-shift tests move positions between intervals, which a battery cannot do without breaking its state of charge.

Every backtest also reports **risk and execution metrics** for the chart window (win rate, profit factor, hourly 95% VaR / expected shortfall, MWh traded and the **break-even trading cost** per MWh at which the edge disappears), plus the annualised daily Sharpe, which always covers the run's whole test period because a week of daily values is too few for a stable ratio, and runs **robustness checks** via `POST /api/custom-strategy/robustness`: the same rule on the earlier period before the final 10 days (out of sample with respect to the test window) and a 5×5 threshold-sensitivity grid around your thresholds. A robust edge shows a plateau of similar P&L around the chosen rule rather than a lone peak.

The robustness check also asks **whether the P&L could be chance** (`src/intraday_power_quant/significance.py`): a one-sided t-test on daily P&L (days, not 15-minute intervals, because interval P&L is autocorrelated), a **day-shuffle permutation test** that applies each day's positions to another day's prices (null: the day-specific forecast adds nothing beyond the typical daily price shape), a **within-day timing permutation test**, the number of days needed for 80% power at the current daily Sharpe, and a Bonferroni adjustment for the number of rules tried in the session. On the final 10 days the cheapest/priciest-20% preset is not significant (daily p ≈ 0.12), and shuffling days keeps most of its P&L, so its edge is mostly the predictable daily price shape.

The CSV template contains the saved timestamps. Keep the `HourUTC,Signal` headers, supply timezone-aware timestamps and numeric signals, and cover every interval in the selected test period. Only use signals available at decision time. Files are sent to the backtest API for calculation; saving rules in your browser does not save the CSV.

Results include cashflow, drawdown, fees, remaining battery energy or Prop equity, a cumulative chart, and an exportable interval log. Battery cashflow excludes the value of remaining energy. Prop results use the existing next-price proxy and daily imbalance settlement. Repeated tuning on the final ten days is exploratory research, not independent validation.

The API accepts declarative rules through `POST /api/custom-strategy`; it does not execute uploaded code. See `/api/docs` for the request schema.

### Formula signals

Choose **Write a formula** in Strategy Lab. For example:

```text
signal = demand + outages - wind - solar
```

`wind` and `solar` use the saved DK1 day-ahead forecasts (MW). `forecast` is the selected price forecast and `baseline` the hourly price baseline (DKK/MWh). `demand` is an alias of the saved `load_fc` forecast (MW). Only `outages` requires a fundamentals CSV with `HourUTC,outages`; the downloadable template leaves missing inputs blank deliberately. Optional `wind` and `solar` columns replace saved inputs for the uploaded series. Every used input must cover the selected test period. Nothing is automatically normalized or filled with zero.

Arithmetic supports +, -, *, /, parentheses and abs, sign, min, max, avg, clamp. Functions operate on values at the same timestamp; avg is not a moving average. Formulas use a bounded arithmetic parser, not Python or JavaScript execution. Configure upper/lower thresholds and direction to convert the signal into actions. Formulas are saved with browser rules; uploaded input files must be loaded again.


### Saved thesis features

The formula editor also accepts all 15 requested lagged features under their exact names: system balance; temperature, humidity, weather wind speed and gas price at lags 96/192/672; and the known-lag gas price daily change and seven-day mean. The expandable feature list inserts variable names into the editor. `load_fc` and its alias `demand` are available without uploads.

`scripts/export_formula_features.py` aligns the source thesis CSV to the 2,116 deployment timestamps, parsing day-first UTC timestamps explicitly. It rejects duplicates, missing coverage and nonfinite values. The exported `deployment_data/formula_features.csv.gz` preserves supplied feature values and lags; its companion manifest records the source filename and SHA-256. No new shifts, interpolation, or normalization are applied. Source units are retained, so scale coefficients appropriately when mixing features.

### Prop replay and current prices

Strategy Lab now runs long/short Prop tests. After running a formula the test replays by itself; use Skip to the end or the timeline slider to move through it. Replay reveals completed intervals and their modeled price-move outcomes; the position shown is the one held during that interval, with the post-settlement position shown separately. Metrics and logs follow the replay cursor.

Up to five runs with identical timestamps can be compared in one browser tab. Each run uses its own formula, thresholds, capital, position size and costs. These are independent full-period tests; switching the inspected run does not switch positions mid-test. A different test period clears the comparison. Strength is signed distance from the threshold midpoint divided by half the threshold gap, oriented toward long/short. +/-100% reaches an entry boundary; it is not a probability or a position-sizing rule.

`GET /api/latest-dk1-prices` returns Energinet's published day-ahead prices for today and tomorrow, with a ten-minute cache. The site no longer shows them; they are published auction prices, not live intraday quotes.
