# Retail Sales Forecasting — How Much Will We Sell Next Month?

**Author:** Oladayo Omotayo — MSc Data Science, University of Aberdeen

## The problem, in plain English

A retailer that cannot see next month coming cannot plan. Order too much stock
and cash sits on shelves; order too little and the best weeks of the year sell
out. Staff rotas, warehouse space and cash-flow forecasts all depend on one
question: **how much revenue is likely in the next few weeks?**

This project answers that question for a real UK online giftware retailer,
using two years of its actual invoices. It also shows *how much trust* to put
in the answer, by testing every forecasting method on past data it had never
seen before recommending one.

## The data

- **Source:** UCI Online Retail II — every invoice line of a UK-based online
  retailer (many customers are wholesalers), 1 December 2009 to
  9 December 2011.
- **Size:** 1,067,371 invoice lines before cleaning; 1,003,745 valid sales
  lines after cleaning, worth **£19,700,963** across 39,584 invoices,
  5,862 identified customers and 43 countries.
- **Licence:** Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine
  Learning Repository. https://doi.org/10.24432/C5CG6D — Creative Commons
  Attribution 4.0 International (CC BY 4.0). The raw data is downloaded by a
  script and is not redistributed in this repository. Customer IDs are
  anonymised in the source; no individual-level data appears anywhere here.

## How it works

![Workflow](figures/00_workflow.svg)

1. **Download** the two years of invoices from the UCI repository.
2. **Clean** them: remove cancellations, duplicated lines, impossible prices
   and non-product charges such as postage, so revenue means money from goods
   actually sold.
3. **Summarise** sales by week, and answer business questions (best countries,
   best products, repeat customers, cancellations) with SQL.
4. **Forecast** weekly revenue four weeks ahead with four different methods,
   and test each method fairly on the last 32 weeks of history.
5. **Decide:** use the winning method's 12-week outlook for stock, staffing
   and cash-flow planning — with an honest margin of error attached.

## What was found

![Dashboard summary](figures/03_dashboard_summary.svg)

- **Christmas drives the business.** Weekly revenue averages £182,272
  (median £163,630) but peaked at £375,813 in the week of 8 November 2010,
  then falls to zero in the Christmas–New Year week when the retailer is
  closed. Any plan built on "last week, repeated" will badly over-order in
  January.
- **The UK is the business:** 85.5% of revenue. The next markets are EIRE
  (3.2%) and the Netherlands (2.8%). The best-selling product by revenue is
  the *Regency Cakestand 3 Tier*.
- **Customers come back.** Of identified customers, 72.3% ordered more than
  once (average 6.25 orders each) — retention is worth more than acquisition
  here.
- **Cancellations are material:** 15.5% of invoices (8,292 of 53,628),
  worth £1,526,668, were cancelled. Forecasting gross orders without
  allowing for this would overstate revenue.
- **Last year is the best guide to next month.** In a fair backtest
  (forecasting the final 32 weeks, four weeks at a time), simply repeating
  the same week last year beat both a statistical trend model and a
  machine-learning model:

  | Method | Typical error (MAE) | RMSE | MAPE |
  | --- | ---: | ---: | ---: |
  | **Same week last year (seasonal naive)** | **£34,333** | **£44,808** | **18.9%** |
  | Gradient boosting (lag features) | £42,818 | £56,040 | 22.2% |
  | Last week repeated (naive) | £47,466 | £58,085 | 24.8% |
  | ETS trend model (damped Holt) | £47,675 | £59,140 | 24.6% |

  That is a 22.9% lower RMSE than the naive baseline. With only two years of
  history and seasonality this strong, a fancier model has too little to
  learn from — an honest result worth knowing before spending on one.

![Backtest: actual vs predicted](figures/04_backtest_actual_vs_predicted.svg)

## What this means for a business decision

- **Plan stock and staffing around the seasonal shape, not the latest week.**
  The 12-week outlook from the end of the data (December 2011 onwards)
  totals about **£1.77 million**, including the Christmas shutdown week —
  versus £3.72 million if November's peak were naively repeated. The naive
  plan would roughly double-order for January.
- **Budget with a margin:** even the best method is typically out by about
  £34k a week (≈19%), so purchase orders and cash reserves should carry that
  buffer rather than treating the forecast as exact.
- **Protect the repeat-customer base and watch cancellations:** with 72% of
  identified customers returning and 15.5% of invoices cancelled, service
  quality and returns handling move revenue as much as marketing does.
- **Revisit machine learning when more history exists.** Gradient boosting
  was second-best; with another year or two of data, plus price, promotion
  and holiday information, it would be expected to overtake the seasonal
  baseline.

![12-week forecast](figures/05_final_forecast.svg)

---

## Technical detail

### Cleaning

Applied in order; every row is flagged rather than deleted, so SQL can still
report on cancellations (`src/analysis.py: flag_and_clean`).

| Step | Rows removed |
| --- | ---: |
| Raw invoice lines | 1,067,371 |
| Cancellations (invoice ID starts with `C`) | 19,494 |
| Non-positive quantity (remaining) | 3,457 |
| Non-positive price (remaining) | 2,750 |
| Non-merchandise codes (`POST`, `DOT`, `M`, `PADS`, `BANK CHARGES`) | 4,255 |
| Missing description (remaining) | 0 (4,382 in raw, all already excluded above) |
| Exact duplicate lines | 33,670 |
| **Valid sales lines kept** | **1,003,745** |

Decisions worth noting:

- **Missing customer IDs are kept for revenue** (226,868 cleaned lines,
  22.6%): they are real sales, so dropping them would understate revenue.
  They are excluded only from customer-level SQL.
- **Outliers are retained.** The 99.9th percentile line is £765, but the
  largest line is £168,470 (quantity 80,995) — plausible for a wholesaler
  and exactly the kind of order a forecast must not pretend away. It is
  counted in `outputs/cleaning_summary.json` and noted as a limitation.
- **Weekly series:** revenue summed into complete Monday-start weeks
  (104 weeks, 7 Dec 2009 – 28 Nov 2011); the partial first/last weeks are
  dropped. The two zero-revenue Christmas weeks are genuine closures and
  are kept — the seasonal model correctly reproduces them.

### Exploration

![Trend and seasonality](figures/01_trend_and_seasonality.svg)

![Top countries and products](figures/02_top_countries_and_products.svg)

### SQL analysis

[`sql/analysis_queries.sql`](sql/analysis_queries.sql) contains six queries —
revenue by country (window-function share), monthly trend with
month-on-month growth (`LAG`), top products, repeat-customer rate (CTE),
cancellation rate, and average order value by country.
[`src/run_sql.py`](src/run_sql.py) executes them with Python's stdlib
`sqlite3` against all 1,067,371 flagged transactions and writes the full
results to [`reports/sql_results.md`](reports/sql_results.md). Headline
results: UK £16,845,284 (85.50%), EIRE £634,893 (3.22%), Netherlands
£549,773 (2.79%); repeat-customer rate 72.26%; cancellation rate 15.46% of
invoices (£1,526,668).

### Forecasting and backtesting

- **Design:** expanding-window rolling-origin backtest over the final
  32 complete weeks; 8 origins, 4-week horizon, 32 forecasts per model.
  No model sees the weeks it predicts.
- **Models:** naive (last value), seasonal naive (same week 52 weeks ago),
  ETS damped Holt trend (statsmodels `ExponentialSmoothing`; a 52-week
  seasonal ETS/SARIMA is not identifiable from two annual cycles), and
  `HistGradientBoostingRegressor` on lag features (1, 2, 3, 4, 8, 13, 26,
  52 weeks), rolling means/std, week-of-year sine/cosine and trend,
  forecast recursively.
- **Metrics:** MAE, RMSE and MAPE from the actual backtest — see the table
  above and `outputs/metrics.json`; every individual prediction is in
  `outputs/backtest_predictions.csv`.
- **Final forecast:** 12 weeks from the winning seasonal-naive model
  (`outputs/final_forecast_12w.csv`, total £1,767,974), with an approximate
  80% interval scaled from backtest RMSE and clipped at zero. The forecast
  includes a £0 week commencing 26 December 2011, mirroring the closure in
  both previous years; if opening patterns change, that week should be
  replaced with a trading estimate.

### How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/download_data.py   # downloads ~45 MB from UCI into data/raw/ (git-ignored)
python src/analysis.py        # cleaning, figures (PNG+SVG), backtest, forecast
python src/run_sql.py         # executes sql/analysis_queries.sql -> reports/sql_results.md
```

The first `analysis.py` run parses the workbook (fast with the
`python-calamine` engine in `requirements.txt`; it falls back to openpyxl)
and caches flagged transactions in `data/processed/transactions.csv.gz`
(git-ignored) so later runs are quick. Use `--refresh` to re-parse.

### Repository structure

```
├── README.md
├── requirements.txt
├── src/
│   ├── download_data.py     # fetch UCI Online Retail II
│   ├── analysis.py          # clean, explore, backtest, forecast, figures
│   └── run_sql.py           # run the SQL, write reports/sql_results.md
├── sql/analysis_queries.sql
├── figures/                 # every figure as .png and .svg (SVG embedded above)
├── reports/sql_results.md   # executed SQL results
├── outputs/                 # metrics.json, cleaning_summary.json, predictions, forecast
└── data/
    ├── raw/                 # git-ignored download
    └── processed/weekly_revenue.csv
```

### Limitations

- Only two annual cycles: annual seasonality can be copied, not reliably
  estimated, which favours the seasonal-naive baseline and limits ETS/SARIMA
  and machine-learning models.
- No external features (price changes, promotions, marketing, weather,
  holiday calendar beyond the observed Christmas closure).
- 22.6% of cleaned lines have no customer ID, so customer metrics describe
  identified customers only.
- Exact-duplicate removal assumes identical lines are data errors, not
  genuinely identical repeat lines on one invoice.
- Very large wholesale lines are retained; a single £168k line moves its
  week materially.
- Data are from 2009–2011 and one retailer; the methods transfer, the
  specific numbers should not be read as today's market.

## Author

**Oladayo Omotayo** — MSc Data Science, University of Aberdeen.
Skills demonstrated: Python (pandas, scikit-learn, statsmodels), SQL,
time-series backtesting, data cleaning, and communicating results for
non-technical decision-makers.
