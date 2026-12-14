# All-India Electricity Load Forecasting

**Live demo:** https://YOUR-APP-NAME.onrender.com
*(The free server sleeps when idle, so the first load can take about a minute.)*

## Overview

This project forecasts India's national electricity demand for the next hour, using past demand, temperature, rainfall, GDP and calendar features. Six machine learning models are compared against a naive previous-hour baseline.

The web app replays historical test data (January–June 2025) and shows forecasted and actual demand. It is **not** a real-time forecast.

## Data

Hourly data from January 2019 to June 2025 (56,587 rows used).

- **Demand:** Kaggle "Hourly Load India" (to April 2024) and Mendeley Data (May 2024 onwards), originating from Grid-India
- **Temperature and rainfall:** a daily national weather dataset, completed with a 10-city climate dataset
- **GDP:** NITI Aayog, one value per fiscal year

## Method

- Cleaned repeated values and spikes; filled gaps of 3 hours or less
- 12 features: demand lags (1, 24 and 168 hours), average temperature, rainfall, GDP, and sine/cosine of hour, day of week and month
- Chronological split: 52,440 training rows (before 2025) and 4,147 test rows (January–June 2025)
- Random Forest, SVR and the boosting models tuned with randomised search on 3 time-ordered folds, choosing the lowest MAPE

## Results on the test set

| Model | MAPE (%) | MAE (MW) | RMSE (MW) | R² |
|---|---:|---:|---:|---:|
| **XGBoost** | **1.06** | **2,117** | **2,827** | **0.978** |
| Gradient Boosting | 1.08 | 2,163 | 2,896 | 0.977 |
| AdaBoost | 1.26 | 2,519 | 3,405 | 0.968 |
| Support Vector Regression | 1.32 | 2,637 | 3,486 | 0.967 |
| Random Forest | 1.33 | 2,655 | 3,534 | 0.966 |
| Multiple Linear Regression | 1.67 | 3,324 | 4,367 | 0.948 |
| Naive (previous hour) | 2.31 | – | – | – |

XGBoost and Gradient Boosting perform about equally; the 0.02-point gap is likely noise. XGBoost is the deployed model.

![MAPE by model](mape_by_model.png)

## Limitations

- Weather inputs are observed daily values, which include hours not yet known at forecast time.
- Data cleaning uses values on both sides of a gap or spike, including in the test period.

## Tech stack

Python, pandas, scikit-learn, XGBoost, FastAPI, HTML/JavaScript, Render

## Run locally

```bash
cd api
pip install -r requirements.txt
python -m uvicorn app:app --reload
```

Then open http://127.0.0.1:8000

## Project structure

```
api/                     web app, model and demo data
dataset/                 cleaned dataset
load_forecasting.ipynb   data preparation, training and evaluation
results_table.csv        model results
```
