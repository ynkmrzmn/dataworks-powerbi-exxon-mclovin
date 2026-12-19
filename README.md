# Oil Field History Matching and 20-Year Production Forecast

**DataWorks Challenge 2026 · Team MCLOVIN**

We used machine learning to history-match a real oil field against 100 reservoir simulations, then
forecast its oil, water and gas production every quarter from April 2008 to January 2028, with a
calibrated uncertainty range. The results are presented in an interactive Power BI dashboard.

![Power BI dashboard: overview page](docs/images/dashboard_overview.png)

The presentation is in [`docs/DataWorks2026_slides.pdf`](docs/DataWorks2026_slides.pdf).

## Key results

| | |
|---|---|
| **Extra oil, Apr 2008 – Jan 2028** | **19.6 million barrels** best estimate (P50), 80% range **12.6 – 29.5 million** |
| History match | **2.54%** error (% of peak rate, 1999–2008), better than the best of the 100 given simulations (2.7%) |
| Blind check on Jan–Mar 2008 | Oil within **1.3%**, water within **1.0%**, both inside the forecast range |
| Uncertainty calibration | The 80% range contained the true outcome for **79%** of unseen test cases |
| Proxy model accuracy | **0.3%** error on 15 unseen test simulations |
| What drives production | Porosity **66%**, permeability **30%**, aquifer 3%, fault transmissibility 0% |

Oil labels follow the oil-industry convention: P90 = low estimate (90% chance of at least this much),
P10 = high estimate.

![Cumulative oil: real field history and the 2008-2028 forecast range](outputs/charts/03_cumulative_oil.png)

## My role

I prepared the source data and built the Power BI dashboard: the data model, the DAX measures, the
what-if parameters and the page design. The machine-learning pipeline was built by the team.

## Power BI dashboard

The dashboard is [`dashboard/dataworks-powerbi-exxon-mclovin.pbix`](dashboard/) (open it with Power BI
Desktop). It has five pages:

| Page | What it shows |
|---|---|
| Homepage | The project at a glance and a button into the report |
| Overview | Low / best / high extra oil, history-match error, cumulative oil and the oil-rate range |
| Scenarios | The 10 forecast scenarios, with a slicer, water cut and a summary table |
| History Match | Real field vs the 10 history matches, what controls production, field operations |
| Economics | Oil price and lifting cost sliders, the economic water-cut limit and margin per scenario |

![Power BI dashboard: economics page, with the oil price slider at USD 55](docs/images/dashboard_economics.png)

Some of the DAX behind it:

```dax
Extra Oil P50 (M bbl) =
( MAX ( forecast_bands[oil_cum_mid] ) - MAX ( field_quarterly[oil_cum] ) ) / 1000000

Economic Water-Cut Limit = 1 - [Lifting Cost Value] / [Oil Price Value]

Margin (USD M) =
DIVIDE (
    SUMX (
        FILTER ( dashboard_data,
            dashboard_data[phase] = "Forecast"
                && dashboard_data[water_cut] < 1 - [Lifting Cost Value] / [Oil Price Value] ),
        ( dashboard_data[oil_rate] * [Oil Price Value]
            - ( dashboard_data[oil_rate] + dashboard_data[water_rate] ) * [Lifting Cost Value] ) * 91.3
    ),
    1000000
)
```

`Oil Price Value` and `Lifting Cost Value` come from what-if parameters (USD 30–120 per barrel of oil,
USD 1–15 per barrel of liquid), so the economic limit and margins update as the sliders move.

The dashboard's data is saved inside the file, so it opens without running anything. To refresh it
from your own run, use *Transform data → Data source settings → Change Source* and point each table to
the CSV files in your `outputs` folder.

## How the pipeline works

| Step | File | What it does |
|---|---|---|
| 0 | `step0_grid_properties.py` | Reads the 3D grid workbooks, measures each case's reservoir (oil in place, pore volume, permeability) and checks every grid against its four parameters |
| 1 | `step1_data_preparation.py` | Builds clean quarterly tables for the 100 simulations and the real field, and verifies the date convention |
| 2 | `step2_forecast_model.py` | Trains a Random Forest forecast model, backtests it and calibrates its uncertainty on unseen cases |
| 3 | `step3_history_matching.py` | Gaussian Process proxy, a 50,000-sample search and 10 diverse history matches |
| 4 | `step4_forecast_scenarios.py` | 900 calibrated futures, the 10 template scenarios, the Jan–Mar 2008 accuracy check and the economics |
| 5 | `step5_charts_and_tables.py` | Charts for the presentation and tables for Power BI |

`run_all.py` runs every step in order, `config.py` holds all settings, `common.py` the shared functions,
and `tests/test_pipeline.py` has 17 automated checks.

### Method

| Stage | Approach | Evidence |
|---|---|---|
| Grid data | All 100 grids read; porosity and permeability follow each case's parameters and the starting pressure and saturations are identical. Oil in place = constant × porosity multiplier | `outputs/grid_checks.csv` |
| Forecast model | Random Forest ensemble applied quarter by quarter: from the current state it predicts the change in total liquid and the water-cut rise per barrel of oil; oil = liquid × (1 − water cut) | Backtests on unseen cases: 3.8% / 5.9% / 10.3% error in total oil from 2004 / 2005 / 2006 |
| Proxy | Gaussian Process: four reservoir parameters → 1999–2008 oil and water rates | 0.3% error on unseen test cases (Random Forest: 0.7%) |
| History match | 50,000 parameter combinations scored with the proxy, the best refined with an optimiser, 10 diverse matches kept | 2.54% mismatch (best given case: 2.7%) |
| Starting point | The forecast starts from the last quarter in the field data (Jan–Mar 2008), so every quarter provided is used | `FORECAST_START_MODE` in `config.py` |
| Accuracy check | Jan–Mar 2008 predicted from January 2008 without seeing it | Oil 1.3% and water 1.0% from the actual value, both inside the P10–P90 range |
| Uncertainty | The model's errors in 90 backtests are reused as possible futures, widened ×1.75 (chosen on validation cases) | The 80% range held the truth for 79% of unseen test cases (63% before calibration) |
| Physical limits | Water cut never falls; total liquid never exceeds its current level | unit tests |

Two alternatives were tested and rejected. Correcting each forecast with its own recent errors did not
improve the backtests, because errors before and after the forecast start were uncorrelated. Limiting
future trends to the range seen just before the forecast cut the backtest coverage to about 30%,
because real trends shift more than recent history suggests.

### Assumptions and limitations

- **Operations:** water injection and well controls after 2008 are assumed to continue as in 2006–08,
  and total liquid cannot grow. In all 100 simulations total liquid follows an operating schedule, so
  different operating decisions after 2008 would change the forecast, water most of all.
- **Extrapolation:** from late 2008 the field moves beyond the states seen in training, so the
  long-term forecast follows the trend the model learned last.
- **Uncertainty horizon:** the range is calibrated on 2–4-year backtests and assumed to hold over 20
  years; it is likely to be too narrow for water.
- **Economics** are illustrative: USD 70 per barrel of oil and USD 5 per barrel of liquid lifted by default.

## Repository layout

```
├── run_all.py, config.py, common.py      pipeline entry point, settings, shared functions
├── step0_ … step5_*.py                   the six pipeline steps
├── tests/test_pipeline.py                automated checks
├── data/                                 put the competition files here (not included)
├── outputs/                              results of our submitted run
│   ├── 09_Template_Deliverable_COMPLETED.xlsx   the 10 forecast cases (gas, oil, water)
│   ├── charts/                                  charts used in the presentation
│   └── *.csv, metrics.json                      tables behind the dashboard, run summary
├── dashboard/                            Power BI dashboard (.pbix)
└── docs/                                 presentation slides and dashboard screenshots
```

## Running it yourself

The competition data belongs to the organisers and is not included. See
[`data/README.md`](data/README.md) for the files you need and where they go.

```
pip install -r requirements.txt
python run_all.py            # about 2-3 minutes using the saved grid measurements
python -m pytest -q          # 17 automated checks
```

Without the six grid workbooks (03–08, 250–330 MB each), step 0 uses the measurements saved in
`outputs/grid_features.csv` and `outputs/grid_checks.csv`. With them, the first run reads them once
(about 7 minutes). The completed deliverable is written to
`outputs/09_Template_Deliverable_COMPLETED.xlsx`.

Each run records the exact Python and package versions in `outputs/requirements_used.txt`. Other
versions give about the same forecast range, but a single template case can shift by up to about
0.5 million barrels. To reproduce our numbers exactly, use the same Python version and
`pip install -r outputs/requirements_used.txt`.

Only load `.joblib` model files you created yourself: loading one can run code.

## Team

Team MCLOVIN: Nurul Shazliana Binti Kamaruzaman, Aliya Nur Irdyna Binti Amran,
Nurus Solihah Binti Mohamed Sadik and Lis Nabilah Binti Zamani.

Built for the DataWorks Challenge 2026. This project is not affiliated with or endorsed by
ExxonMobil, and the competition data is not included in this repository.
