# Sales Forecasting System

## Overview

This project is an end-to-end time series forecasting system built to predict the next 8 weeks of sales using historical sales data.

The system:
- preprocesses the dataset
- creates forecasting features
- trains multiple forecasting models
- compares model performance using RMSE
- selects the best model automatically
- serves predictions using FastAPI

---

## Dataset

The dataset contains:
- State
- Date
- Total Sales
- Category

---

## Preprocessing

The following preprocessing steps were performed:
- Converted dates into datetime format
- Sorted records chronologically
- Handled missing dates
- Filled missing values using interpolation

---

## Feature Engineering

Created features:
- lag_1
- lag_7
- rolling_mean_7
- day_of_week
- month

---

## Models Implemented

The following forecasting models were trained and compared:

1. SARIMA
2. Facebook Prophet
3. XGBoost
4. LSTM

---

## Model Evaluation

Models were evaluated using RMSE.

| Model | RMSE |
|---|---|
| SARIMA | 246426700 |
| Prophet | 72618559 |
| XGBoost | 28141769 |
| LSTM | 55502090 |

### Best Model
XGBoost achieved the lowest RMSE.

---

## API

### Endpoint

```http
POST /forecast
Example Request
{
  "state": "California"
}
Example Response
{
  "state": "California",
  "prediction": [
    844256512,
    844256512
  ]
}
Project Structure
QuickHyre AI/

│── data/
│── models/
│── app.py
│── preprocess.py
│── train.py
│── requirements.txt
│── README.md
Installation

#Install dependencies:

pip install -r requirements.txt
Run Training
py train.py
Run API
py -m uvicorn app:app --reload
Open Swagger UI
http://127.0.0.1:8000/docs
Technologies Used
Python
Pandas
NumPy
FastAPI
Statsmodels
Prophet
XGBoost
TensorFlow / Keras
Scikit-learn
Conclusion

This project combines:

preprocessing
feature engineering
machine learning
deep learning
and backend API development
